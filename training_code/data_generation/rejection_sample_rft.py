"""Rejection-sampling data for a LoRA on the parser (llm/finetune.py).

1. Questions the LLM already gets right in a train llm_first run keep their spec.
2. Questions it gets wrong are re-asked with sampling (up to --candidates specs each,
   drawn a few at a time); a sampled spec is kept when its executed answer matches
   the truth and it is not a likely false positive.
3. Each kept question may add one paraphrase with the same spec.

Only the train split (by shop) is used, so validation and internal_test stay unseen.
The output holds train questions: it goes under .cache/ and is never committed.

When the parser's prompt changes, --rebuild re-renders the prompts of an existing data
file with the current prompt (same questions, same specs; no model, no sampling).

    python training_code/data_generation/rejection_sample_rft.py --split train --candidates 12
    python training_code/data_generation/rejection_sample_rft.py --rebuild .cache/datamate_lab/finetune-<time>/data.jsonl
    .cache/venv-train/Scripts/python.exe training_code/src/train_unsloth_lora.py --dataset <output>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _path in (ROOT / "src", ROOT / "training_code"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from demo_lab.llm.rulebook import load_rules  # noqa: E402
from demo_lab.llm.examples import ExampleStore  # noqa: E402
from demo_lab.llm.finetune import CANDIDATES, Rescuer, paraphrase, reply, rescue_rows, training_set, verified_rows  # noqa: E402
from demo_lab.llm.query_parser import QueryParser  # noqa: E402
from demo_lab.paths import RUNS_DIR, TRAIN_DIR  # noqa: E402
from demo_lab.pipeline import build_pipeline, load_model  # noqa: E402
from demo_lab.runlog import logged_run  # noqa: E402


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def newest_train_run() -> Path:
    runs = sorted(RUNS_DIR.glob("pipeline-train-llm_first-*/trace.jsonl"), key=lambda p: p.stat().st_mtime)
    if not runs:
        raise SystemExit("no train llm_first run: python src/demo_lab/scripts/run_pipeline.py --split train --policy llm_first")
    return runs[-1].parent


@logged_run("rejection_sample_rft")
def main() -> None:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--split", default="train", choices=["train"], help="only train: held-out splits stay unseen")
    args.add_argument("--run", type=Path, default=None, help="train llm_first run folder (default: newest)")
    args.add_argument("--candidates", type=int, default=CANDIDATES, help="sampled specs per missed question, at most")
    args.add_argument("--output", type=Path, default=None)
    args.add_argument("--rebuild", type=Path, default=None, help="data file whose prompts are re-rendered")
    options = args.parse_args()
    output = options.output or RUNS_DIR / f"finetune-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}" / "data.jsonl"
    if options.rebuild:
        rebuild(options.rebuild, output)
        return

    run = options.run or newest_train_run()
    if json.loads((run / "report.json").read_text(encoding="utf-8")).get("split") != "train":
        raise SystemExit(f"{run.name} is not a train run")
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(run / "trace.jsonl")
    questions = {q["id"]: q for q in read_jsonl(TRAIN_DIR / "questions.jsonl")}

    # The base model samples the rescues: the default adapter learned these train questions,
    # so its "rescues" would be recall, not specs the base model can be taught to find.
    pipeline = build_pipeline(policy="llm_first", model=load_model(lora_path=None))
    rescuer = Rescuer(pipeline.parser, str(TRAIN_DIR / "calendar.csv"), TRAIN_DIR / "data", options.candidates)

    def example(row: dict, source: str, messages: list, spec: dict) -> dict:
        return {"id": row["id"], "business_id": row["business_id"], "source": source,
                "messages": messages, "reply": reply(spec), "spec": spec}

    verified = [example(row, "verified", rescuer.messages(questions[row["id"]], row["normalized"])[0], row["llm"]["raw"])
                for row in verified_rows(rows)]
    candidates = rescue_rows(rows)
    rescued = []
    for index, row in enumerate(candidates, 1):
        found = rescuer.rescue(questions[row["id"]], row["normalized"], row["truth"])
        if found:
            rescued.append(example(row, "rescued", found["messages"], found["spec"]))
        print(f"rescue {index}/{len(candidates)}: {len(rescued)} rescued", flush=True)

    kept = training_set(verified, rescued)
    by_id = {row["id"]: row for row in rows}
    paraphrased = []
    for item in kept:
        row = by_id[item["id"]]
        text = paraphrase(row["normalized"], item["spec"])
        if text:
            messages = rescuer.messages(questions[row["id"]], text)[0]
            paraphrased.append({**example(row, item["source"] + "_paraphrase", messages, item["spec"])})
    with output.open("w", encoding="utf-8") as handle:
        for item in kept + paraphrased:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    summary = {"run": run.name, "verified": len(verified), "rescue_candidates": len(candidates),
               "rescued": len(rescued), "kept": len(kept), "paraphrases": len(paraphrased),
               "examples": len(kept) + len(paraphrased)}
    (output.parent / "data_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary), "->", output)


def rebuild(source: Path, output: Path) -> None:
    """Write `source`'s examples to `output` with prompts rendered by the current parser."""
    items = read_jsonl(source)
    summary = json.loads((source.parent / "data_summary.json").read_text(encoding="utf-8"))
    by_id = {row["id"]: row for row in read_jsonl(RUNS_DIR / summary["run"] / "trace.jsonl")}
    questions = {q["id"]: q for q in read_jsonl(TRAIN_DIR / "questions.jsonl")}
    parser = QueryParser(None, load_rules(str(TRAIN_DIR / "rulebook.md")), ExampleStore.load())
    rescuer = Rescuer(parser, str(TRAIN_DIR / "calendar.csv"), TRAIN_DIR / "data")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for item in items:
            text = by_id[item["id"]]["normalized"]
            if item["source"].endswith("_paraphrase"):
                text = paraphrase(text, item["spec"])
            messages = rescuer.messages(questions[item["id"]], text)[0]
            handle.write(json.dumps({**item, "messages": messages}, ensure_ascii=False) + "\n")
    (output.parent / "data_summary.json").write_text(
        json.dumps({**summary, "rebuilt_from": source.parent.name}, indent=1), encoding="utf-8")
    print(f"{len(items)} examples re-rendered -> {output}")


if __name__ == "__main__":
    main()
