"""How the intent view (guard/intent_view.py) would gate P0's answers, on any labelled set.

Step 1 (--answer): P0 answers a set and each answer is kept with its reason and status
(the question text too, for the encoder) in .cache/datamate_lab/jepa/answers/<name>.jsonl.
Step 2 (--encoder): for a grid of neighbour floors and counts, what the gate does to the
answers P0 gave: correct answers it would turn away, wrong ones it would catch, and the PA
before and after. Sets of held-out shops are reported by family only.

    python training_code/src/eval_intent_gate.py --answer validation wild/validation
    python training_code/src/eval_intent_gate.py --encoder models/intent-encoder-<time> --sets wild_validation ...
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

ANSWERS = ROOT / ".cache" / "datamate_lab" / "jepa" / "answers"
GATED_BRANCHES = {"p0", "p0_agreed", "p0_defined_term", "p0_reads_more", "p0_fallback"}


def answer(split: str, synthetic: str) -> Path:
    from datamate.evaluation.runs import LabConfig, load_split, split_by_shop
    from datamate.evaluation.scoring import score_answer
    from datamate.paths import RUNS_DIR
    from datamate.pipeline import answer_all, build_pipeline
    config = LabConfig(root=ROOT, run_dir=RUNS_DIR / "_intent_gate")
    split_by_shop(config)
    if synthetic == "real":
        questions, truths = load_split(config, split)
        families = {}
    else:
        folder = ROOT / ".cache" / "datamate_lab" / synthetic
        read = lambda f: [json.loads(l) for l in (folder / f).open(encoding="utf-8") if l.strip()]
        questions, truths = read("questions.jsonl"), read("answers.jsonl")
        families = {r["id"]: r["family"] for r in read("families.jsonl")} if (folder / "families.jsonl").exists() else {}
    pipeline = build_pipeline(policy="p0_only")
    rows = []
    for question, truth, result in zip(questions, truths, answer_all(pipeline, questions, 1)):
        final, trace = result
        rows.append({"id": question["id"], "shop": question["business_id"], "question": question["question"],
                     "family": families.get(question["id"], "real"), "branch": trace.final_branch,
                     "reason": trace.p0_reason, "status": score_answer(final, truth)[1]})
    ANSWERS.mkdir(parents=True, exist_ok=True)
    out = ANSWERS / f"{split}_{synthetic.replace('/', '_')}.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(len(rows), "answers ->", out, dict(Counter(r["status"] for r in rows)))
    return out


def gate(encoder: Path, names: list[str], floors: list[float], ks: list[int]) -> None:
    from datamate.guard.intent_view import IntentView
    view = IntentView(encoder)
    for name in names:
        rows = [json.loads(l) for l in (ANSWERS / f"{name}.jsonl").open(encoding="utf-8")]
        embedded = view.embed([r["question"] for r in rows])  # once per set; neighbours from it
        sims_all = embedded @ view.vectors.T
        print(f"\n== {name}: {len(rows)} answers, {dict(Counter(r['status'] for r in rows))}")
        for k in ks:
            for floor in floors:
                view.calibrate(k, floor)
                moved = defaultdict(Counter)
                for i, r in enumerate(rows):
                    if r["branch"] not in GATED_BRANCHES or r["status"] == "abstain":
                        continue
                    ranked = sorted(((s, j) for j, s in enumerate(sims_all[i].tolist())
                                     if view.shops[j] != r["shop"]), reverse=True)[:k]
                    view.neighbours = lambda q, shop=None, ranked=ranked: [(s, view.classes[j]) for s, j in ranked]
                    if view.disagrees(r["question"], r["reason"] or "", r["shop"]):
                        moved[r["family"]][r["status"]] += 1
                n = len(rows)
                c = sum(r["status"] == "correct" for r in rows)
                w = sum(r["status"] == "incorrect" for r in rows)
                lost = sum(m["correct"] for m in moved.values())
                caught = sum(m["incorrect"] for m in moved.values())
                print(f"  k={k} floor={floor:.2f}: caught {caught:3} wrong, lost {lost:3} correct, "
                      f"PA {(c - w) / n:.4f} -> {(c - lost - (w - caught)) / n:.4f}  "
                      + " ".join(f"{f}:-{m['correct']}c/-{m['incorrect']}w" for f, m in sorted(moved.items())))


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--answer", nargs=2, metavar=("SPLIT", "SET"), help='a split and a set folder, or "real"')
    args.add_argument("--encoder", type=Path)
    args.add_argument("--sets", nargs="+", default=[])
    args.add_argument("--floors", type=float, nargs="+", default=[0.7, 0.75, 0.8, 0.85, 0.9])
    args.add_argument("--ks", type=int, nargs="+", default=[3, 5, 8])
    opts = args.parse_args()
    if opts.answer:
        answer(*opts.answer)
    if opts.encoder:
        gate(opts.encoder, opts.sets, opts.floors, opts.ks)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
