import sys
import time
import json
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demo_lab.pipeline import build_pipeline
from demo_lab.evaluation.scoring import score_answer

print("=" * 80)
print("TESTING FULL WAREHOUSE & INVENTORY QUESTIONS ACROSS ALL SHOPS (KHO HÀNG / TỒN KHO)")
print("=" * 80)

# Filter all inventory/warehouse/stock questions
keywords = ['kho', 'tồn', 'ton', 'nhập', 'nhap', 'xuất', 'xuat', 'lô', 'hạn dùng', 'han dung', 'thẻ kho', 'the kho', 'giá vốn', 'gia von']

q_map = {}
with open(ROOT / "train" / "questions.jsonl", encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        if any(k in d["question"].lower() for k in keywords):
            q_map[d["id"]] = d

truths = {}
with open(ROOT / "train" / "answers.jsonl", encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        if d["id"] in q_map:
            truths[d["id"]] = d

print(f"Total warehouse/inventory questions identified: {len(q_map)} across {len(set(q['business_id'] for q in q_map.values()))} shops.")

pipeline = build_pipeline(policy="p0_only")

correct = 0
wrong = 0
abstain = 0
wrong_details = []
abstain_details = []

t0 = time.time()
for idx, (qid, q) in enumerate(q_map.items(), 1):
    gt = truths[qid]
    pred, tr = pipeline.answer(q)
    score, status = score_answer(pred, gt)

    if status == "correct":
        correct += 1
    elif status == "abstain":
        abstain += 1
        abstain_details.append((q, gt, pred, tr))
    else:
        wrong += 1
        wrong_details.append((q, gt, pred, tr))

    if idx % 50 == 0 or idx == len(q_map):
        print(f"[{idx}/{len(q_map)}] Correct: {correct}, Wrong: {wrong}, Abstain: {abstain}", flush=True)

elapsed = round(time.time() - t0, 2)
print("\n" + "=" * 80)
print(f"FULL WAREHOUSE / INVENTORY TEST RESULTS ({len(q_map)} questions in {elapsed}s):")
print(f"  Total Questions: {len(q_map)}")
print(f"  Correct (C)    : {correct} ({correct/len(q_map)*100:.2f}%)")
print(f"  Wrong (W)      : {wrong} ({wrong/len(q_map)*100:.2f}%)")
print(f"  Abstain (A)    : {abstain} ({abstain/len(q_map)*100:.2f}%)")
if correct + wrong > 0:
    print(f"  Accuracy on Ans: {correct/(correct+wrong)*100:.2f}%")
print(f"  Penalized Acc  : {(correct - wrong)/len(q_map):+.4f}")
print("=" * 80)

if wrong_details:
    print(f"\nWRONG QUESTIONS ({len(wrong_details)}):")
    for q, gt, pred, tr in wrong_details:
        print(f"  [{q['id']}] ({q['business_id']}) {q['question']}")
        print(f"    Pred: {pred.get('type')}, {pred.get('answer')}")
        print(f"    Exp : {gt.get('type')}, {gt.get('answer')}")
        print(f"    Branch: {tr.final_branch} | Reason: {tr.p0_reason}")

if abstain_details:
    print(f"\nABSTAIN QUESTIONS ({len(abstain_details)}):")
    for q, gt, pred, tr in abstain_details[:10]:
        print(f"  [{q['id']}] ({q['business_id']}) {q['question']}")
        print(f"    Exp : {gt.get('type')}, {gt.get('answer')}")
        print(f"    Branch: {tr.final_branch} | Reason: {tr.p0_reason}")
