import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')

p = Path('result/deep_audit_v7/train_details.jsonl')
if not p.exists():
    print("File not found")
    sys.exit(0)

rows = [json.loads(l) for l in p.read_text(encoding='utf-8').splitlines() if l.strip()]
strict_counts = {}
for r in rows:
    st = r.get('strict_status', 'none')
    strict_counts[st] = strict_counts.get(st, 0) + 1

correct = strict_counts.get('correct', 0)
incorrect = strict_counts.get('incorrect', 0)
abstain = strict_counts.get('abstain', 0)
total = len(rows)
pa = (correct - incorrect) / total if total > 0 else 0
print(f"=== PROGRESS: {total}/3000 ===")
print(f"Correct: {correct} ({correct/total*100:.1f}%) | Incorrect: {incorrect} ({incorrect/total*100:.1f}%) | Abstain: {abstain} ({abstain/total*100:.1f}%)")
print(f"Penalized Accuracy (PA): {pa:+.4f}\n")

incorrects = [r for r in rows if r.get('strict_status') == 'incorrect']
print(f"--- Sample Incorrect ({len(incorrects)} total) ---")
for r in incorrects[-10:]:
    gt = r.get('ground_truth', {})
    pred = r.get('prediction', {})
    print(f"[{r['business_id']}] {r['question']}")
    print(f"  Pred: ({pred.get('type')}) {pred.get('answer')} | GT: ({gt.get('type')}) {gt.get('answer')}")
    print(f"  Reason: {r.get('reason')}\n")
