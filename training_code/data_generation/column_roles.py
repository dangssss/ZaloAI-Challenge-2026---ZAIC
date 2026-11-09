"""Column-role data, and scores of the base model and the column adapter (llm/column_roles.py).

    python training_code/data_generation/column_roles.py build
    python training_code/data_generation/column_roles.py eval --model base      # few-shot, no training (baseline A)
    python training_code/data_generation/column_roles.py eval --model columns   # the column adapter (B)

`build` reads every README-described column of the shops of each split (the shop split of
evaluation/runs.py: the adapter trains on the train shops only; validation and
internal_test shops are held out) and writes, per split, .cache/datamate_lab/column_roles/
<split>.jsonl. A column gives three examples: its header with the README description,
its header alone, and an opaque header ("Cột 7") alone, so the values must carry the
answer. The label is the role the organiser description names (teacher_role).
The training file is in train_unsloth_lora.py's format ({"messages", "reply"}).

`eval` asks a running vLLM server (vllm_wsl.sh) for every held-out example, eight at a
time, and reports accuracy overall, per variant and per role, with the confusions; the
run log (runlog.py) keeps every answer.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _path in (ROOT / "src", ROOT / "training_code"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import pandas as pd  # noqa: E402

from datamate.engine_core.ingestion import strip_accents  # noqa: E402
from datamate.ingest.attributes import NAMED, _labels, _looks_like  # noqa: E402
from datamate.ingest.shop_readme import load_shop_readme  # noqa: E402
from datamate.ingest.workspace import load_lab_workspace  # noqa: E402
from datamate.llm.column_roles import (COLUMN_LORA, VALUES_SHOWN, ask, messages, read_role, reply,  # noqa: E402
                                       teacher_role)
from datamate.paths import RUNS_DIR, TRAIN_DIR  # noqa: E402
from datamate.runlog import current, logged_run  # noqa: E402

OUT_DIR = RUNS_DIR / "column_roles"
SPLITS = {"train": "train_businesses", "validation": "val_businesses", "internal_test": "internal_test_businesses"}
BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
MAX_OTHER_SHARE = 0.35  # "other" columns (dates, money, quantities) are most columns; keep them a minority
SEED = 20261104


def _values(column: pd.Series, rng: random.Random) -> list[str]:
    """Up to VALUES_SHOWN distinct values: the most frequent half, the rest drawn at random."""
    values = column.dropna().map(lambda v: str(v).strip()[:40])
    counts = values[values != ""].value_counts()
    if counts.empty:
        return []
    top = list(counts.index[: VALUES_SHOWN // 2])
    rest = [v for v in counts.index[VALUES_SHOWN // 2:]]
    picked = top + rng.sample(rest, min(len(rest), VALUES_SHOWN - len(top)))
    rng.shuffle(picked)
    return picked


def shop_columns(shop: str, rng: random.Random) -> list[dict]:
    """Every README-described column of a shop that loading kept, with its values and teacher role."""
    readme = load_shop_readme(TRAIN_DIR / "data" / shop)
    ws = load_lab_workspace(shop, TRAIN_DIR / "data")
    out = []
    for section in getattr(readme, "sections", None) or []:
        table = next((key for key in section.table_keys if key in ws.tables), None)
        if table is None:
            continue
        frame = ws.tables[table]
        headers = list(section.columns)
        for header, description in section.columns.items():
            column = strip_accents(header)
            if column not in frame:
                continue
            values = _values(frame[column], rng)
            if not values:
                continue
            out.append({"shop": shop, "table": section.sheet or section.file_name, "header": header,
                        "description": description.strip(), "other_headers": [h for h in headers if h != header][:12],
                        "values": values, "role": teacher_role(description), "source": "readme"})
    return out + rule_columns(shop, ws, {(c["table"], strip_accents(c["header"])) for c in out}, rng)


# attribute roles the ingestion rules read off a column's name or values (ingest/attributes.py)
RULE_ROLES = {"_channel": "channel", "_payment_method": "payment_method", "_customer_group": "customer_group",
              "_seller": "staff", "_category": "category", "_unit": "unit"}


def rule_columns(shop: str, ws, described: set, rng: random.Random) -> list[dict]:
    """Attribute columns the README does not describe but the ingestion rules recognise by
    name or by values: few shops describe their channel, payment or staff columns, so
    without them the adapter would see one or two such columns of each kind."""
    seen, out = set(), []
    for name, frame in ws.tables.items():
        if name == "sales" or id(frame) in seen:
            continue
        seen.add(id(frame))
        raw = [c for c in frame.columns if not str(c).startswith("_")]
        for column in raw:
            if any(column == key for _, key in described):
                continue
            role = None
            for target, label in RULE_ROLES.items():
                named = re.search(NAMED[target], str(column)) or _looks_like(frame[column], target)
                if named and _labels(frame[column]):
                    role = label
                    break
            if role is None:
                continue
            values = _values(frame[column], rng)
            if values:
                out.append({"shop": shop, "table": name, "header": str(column).replace("_", " "), "description": "",
                            "other_headers": [str(c).replace("_", " ") for c in raw if c != column][:12],
                            "values": values, "role": role, "source": "rule"})
    return out


def variants(column: dict, rng: random.Random) -> list[dict]:
    opaque = f"Cột {rng.randint(2, 15)}"
    others = column["other_headers"]
    described = [{**column, "variant": "described"}] if column["description"] else []
    return [*described,
            {**column, "description": "", "variant": "header_only"},
            {**column, "header": opaque, "description": "", "variant": "opaque",
             "other_headers": [f"Cột {i}" if rng.random() < 0.5 else h for i, h in enumerate(others, 1)]}]


def build(shops_by_split: dict[str, list[str]]) -> dict[str, int]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sizes = {}
    for split, shops in shops_by_split.items():
        rng = random.Random(SEED)
        rows = []
        for shop in shops:
            for column in shop_columns(shop, rng):
                rows += variants(column, rng)
        if split == "train":  # the training file keeps "other" a minority
            other = [r for r in rows if r["role"] == "other"]
            named = [r for r in rows if r["role"] != "other"]
            keep = int(len(named) * MAX_OTHER_SHARE / (1 - MAX_OTHER_SHARE))
            rows = named + rng.sample(other, min(len(other), keep))
            rng.shuffle(rows)
        with (OUT_DIR / f"{split}.jsonl").open("w", encoding="utf-8") as out:
            for row in rows:
                out.write(json.dumps({**row, "messages": messages(row), "reply": reply(row["role"])},
                                     ensure_ascii=False) + "\n")
        sizes[split] = len(rows)
        print(split, len(rows), dict(Counter(r["role"] for r in rows)), flush=True)
    return sizes


def evaluate(url: str, model: str, splits: list[str], workers: int) -> dict:
    rows = [json.loads(line) for split in splits
            for line in (OUT_DIR / f"{split}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    served = BASE_MODEL if model == "base" else COLUMN_LORA

    def one(row: dict) -> dict:
        try:
            text, seconds = ask(url, served, messages(row, few_shot=model == "base"))
        except Exception as error:  # noqa: BLE001  a failed call is a miss, counted apart
            return {**row, "answer": None, "error": repr(error)[:200], "seconds": None}
        return {**row, "answer": read_role(text), "raw": text[:80], "seconds": round(seconds, 3)}

    with ThreadPoolExecutor(workers) as pool:
        answered = list(pool.map(one, rows))
    run = current()
    by_variant, by_role, confusions = defaultdict(Counter), defaultdict(Counter), Counter()
    for row in answered:
        ok = row["answer"] == row["role"]
        by_variant[row["variant"]][ok] += 1
        by_role[row["role"]][ok] += 1
        if not ok:
            confusions[f"{row['role']} -> {row['answer']}"] += 1
        run.event("column", shop=row["shop"], header=row["header"], variant=row["variant"], role=row["role"],
                  answer=row["answer"], seconds=row.get("seconds"), error=row.get("error"))
    rate = lambda c: round(c[True] / max(1, c[True] + c[False]), 4)
    # wrong named roles are the costly answers: ingestion would read the column as something it is not
    named_wrong = sum(1 for r in answered if r["answer"] not in (r["role"], "other", None))
    report = {"model": model, "examples": len(answered), "accuracy": rate(Counter(r["answer"] == r["role"] for r in answered)),
              "named_wrong": named_wrong, "errors": sum(1 for r in answered if r.get("error")),
              "by_variant": {k: rate(v) for k, v in sorted(by_variant.items())},
              "by_role": {k: rate(v) for k, v in sorted(by_role.items())},
              "confusions": dict(confusions.most_common(15))}
    run.metric(**{k: v for k, v in report.items() if k != "confusions"}, confusions=report["confusions"])
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return report


@logged_run("column_roles")
def main() -> None:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("command", choices=["build", "eval"])
    args.add_argument("--model", default="base", choices=["base", "columns"])
    args.add_argument("--splits", nargs="*", default=["validation", "internal_test"], help="eval: held-out splits")
    args.add_argument("--vllm-url", default="http://localhost:8000/v1")
    args.add_argument("--workers", type=int, default=8)
    options = args.parse_args()
    if options.command == "build":
        manifest = json.loads((RUNS_DIR / "p0" / "labeled_split" / "manifest.json").read_text(encoding="utf-8"))
        current().metric(**build({split: manifest[key] for split, key in SPLITS.items()}))
    else:
        evaluate(options.vllm_url, options.model, options.splits, options.workers)


if __name__ == "__main__":
    main()
