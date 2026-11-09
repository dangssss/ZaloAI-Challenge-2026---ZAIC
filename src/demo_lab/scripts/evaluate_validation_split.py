import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from demo_lab.pipeline import build_pipeline
from demo_lab.evaluation.runs import LabConfig, prepare_run, split_by_shop, load_split
from demo_lab.evaluation.scoring import score_answer
from demo_lab.paths import RUNS_DIR

import shutil
if (RUNS_DIR / "eval_val").exists():
    shutil.rmtree(RUNS_DIR / "eval_val")

print("Loading held-out validation split (710 questions across held-out businesses)...")
config = LabConfig(root=ROOT, run_dir=RUNS_DIR / "eval_val")
prepare_run(config)
split_by_shop(config)
questions, truths = load_split(config, "validation")
print(f"Loaded {len(questions)} validation questions.")

pipeline = build_pipeline(policy="p0_only")

correct = 0
wrong = 0
abstain = 0
wrong_items = []
abstain_items = []

t0 = time.time()
for idx, (q, gt) in enumerate(zip(questions, truths), 1):
    pred, tr = pipeline.answer(q)
    score, status = score_answer(pred, gt)
    
    if status == "correct":
        correct += 1
    elif status == "abstain":
        abstain += 1
        abstain_items.append((q, gt, pred, tr))
    else:
        wrong += 1
        wrong_items.append((q, gt, pred, tr))
        
    if idx % 50 == 0 or idx == len(questions):
        print(f"[{idx}/{len(questions)}] C={correct}, W={wrong}, A={abstain} | Acc on answered: {correct/(correct+wrong):.4f}" if (correct+wrong) > 0 else f"[{idx}/{len(questions)}] C={correct}, W={wrong}, A={abstain}", flush=True)

elapsed = round(time.time() - t0, 2)
pa = (correct - wrong) / len(questions)

print("\n" + "=" * 80)
print(f"VALIDATION SPLIT RESULTS ({len(questions)} questions in {elapsed}s):")
print(f"  Total Questions: {len(questions)}")
print(f"  Correct (C)    : {correct} ({correct/len(questions)*100:.2f}%)")
print(f"  Wrong (W)      : {wrong} ({wrong/len(questions)*100:.2f}%)")
print(f"  Abstain (A)    : {abstain} ({abstain/len(questions)*100:.2f}%)")
print(f"  Penalized Acc  : {pa:+.4f}")
print("=" * 80)

if wrong_items:
    print(f"\nRemaining WRONG items ({len(wrong_items)}):")
    for q, gt, pred, tr in wrong_items:
        print(f"  [{q['id']}] {q['question']}")
        print(f"    Pred: {pred.get('type')}, {pred.get('answer')}")
        print(f"    Exp : {gt.get('type')}, {gt.get('answer')}")
        print(f"    Branch: {tr.final_branch} | Reason: {tr.p0_reason}")

if abstain_items:
    print(f"\nRemaining ABSTAIN items ({len(abstain_items)}):")
    for q, gt, pred, tr in abstain_items:
        print(f"  [{q['id']}] {q['question']}")
        print(f"    Exp : {gt.get('type')}, {gt.get('answer')}")
        print(f"    Branch: {tr.final_branch} | Reason: {tr.p0_reason}")
