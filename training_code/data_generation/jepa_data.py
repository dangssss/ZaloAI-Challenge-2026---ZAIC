"""Training pairs for the intent encoder (guard/intent_view.py, train_jepa_intent.py).

Anchors: train-split questions (real and synthetic) that P0 answers right, each with the
kind of its answer (`reason_class` of P0's reason). Views: the anchor itself and noisy
rewrites of it from every noise maker of the lab:

    perturb_questions.py   no_marks, short_forms, filler, typo, month_style
    canon_data.py          1-3 kinds stacked (teencode of half A included)
    wild_noise.py          keystroke slips (keys), a slip in a name (names)

Base-model chat rewrites are left out on purpose, so the llm_chat family of the wild set
stays a measure of noise the encoder never saw. Train-split shops only.

    python training_code/data_generation/jepa_data.py --traces <trace.jsonl> [<trace.jsonl> ...]
    -> .cache/datamate_lab/jepa/data.jsonl, labels.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _path in (ROOT / "src", ROOT / "training_code"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from data_generation import canon_data as cd  # noqa: E402
from data_generation import perturb_questions as pq  # noqa: E402
from data_generation import wild_noise as wn  # noqa: E402
from datamate.evaluation.runs import LabConfig, load_split, split_by_shop  # noqa: E402
from datamate.guard.intent_view import reason_class, shared_words  # noqa: E402

OUT = ROOT / ".cache" / "datamate_lab" / "jepa"
SEED = 20261113
MIN_CLASS = 3  # a kind of answer seen fewer times is folded into "other"


def anchors(traces: list[Path]) -> list[dict]:
    """Questions P0 answered right, from train-split runs (trace.jsonl rows)."""
    config = LabConfig(root=ROOT, run_dir=OUT / "_split")
    split_by_shop(config)
    train_ids = {q["id"] for q in load_split(config, "train")[0]}
    out, seen = [], set()
    for trace in traces:
        for line in trace.open(encoding="utf-8"):
            row = json.loads(line)
            real = row["id"] in train_ids or row["id"].startswith("syn_")
            if row.get("status") != "correct" or not real or row["question"] in seen or not row.get("p0_reason"):
                continue
            seen.add(row["question"])
            out.append({"id": row["id"], "shop": row["business_id"], "question": row["question"],
                        "reason": row["p0_reason"]})
    return out


def views(question: str, rng: random.Random, common: frozenset[str]) -> list[tuple[str, str]]:
    """(kind, text): the question itself and its noisy rewrites (each kind that changes it)."""
    out = [("clean", question)]
    for kind, make in pq.KINDS.items():
        out.append((kind, make(question, rng)))
    for _ in range(2):
        text, names = cd.noisy(cd.styled(question, rng), rng, 1, 3)
        out.append(("stacked:" + "+".join(names), text))
    out.append(("keys", wn.keys(question, rng, common)[0]))
    out.append(("names", wn.name_slip(question, rng, common)[0]))
    seen, unique = set(), []
    for kind, text in out:
        if text and text not in seen:
            seen.add(text)
            unique.append((kind, text))
    return unique


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--traces", type=Path, nargs="+", required=True)
    options = args.parse_args()
    rows = anchors(options.traces)
    by_shop = defaultdict(list)
    for row in rows:
        by_shop[row["shop"]].append(row["reason"])
    shared = shared_words(by_shop)
    for row in rows:
        row["label"] = reason_class(row["reason"], shared)
    counts = Counter(row["label"] for row in rows)
    for row in rows:
        if counts[row["label"]] < MIN_CLASS or not row["label"]:
            row["label"] = "other"
    config = LabConfig(root=ROOT, run_dir=OUT / "_split")
    common = wn.common_words(load_split(config, "train")[0])
    rng = random.Random(SEED)
    pairs = []
    for row in rows:
        for kind, text in views(row["question"], rng, common):
            pairs.append({"id": row["id"], "shop": row["shop"], "anchor": row["question"], "view": text,
                          "kind": kind, "label": row["label"]})
    rng.shuffle(pairs)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "data.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs), encoding="utf-8")
    labels = Counter(row["label"] for row in rows)
    (OUT / "labels.json").write_text(json.dumps({"shared": sorted(shared), "classes": dict(labels.most_common()),
                                                 "anchors": rows}, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"{len(rows)} anchors, {len(labels)} kinds, {len(pairs)} pairs -> {OUT}")
    for label, n in labels.most_common(12):
        print(f"  {n:4} {label}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
