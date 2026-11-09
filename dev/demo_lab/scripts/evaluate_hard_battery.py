import json
import time
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8', line_buffering=True)
sys.path.insert(0, r'd:\THIZALO')

from app.ingestion import get_workspace
from app.temporal import TemporalEngine
from demo_lab.p0.planner import LabPlanner
from app.evaluation.scorer import evaluate_single_answer

# Load from scratch/hard_battery.json
with open('scratch/hard_battery.json', 'r', encoding='utf-8') as f:
    hard_items = json.load(f)

# Add conjunctive questions
with open('train/questions.jsonl', 'r', encoding='utf-8') as f:
    questions = {q['id']: q for q in (json.loads(line) for line in f)}

with open('train/answers.jsonl', 'r', encoding='utf-8') as f:
    answers = {a['id']: a for a in (json.loads(line) for line in f)}

for conj_id in ["q_43df08e6cce8", "q_894293484b95"]:
    if conj_id in questions and conj_id in answers:
        q = questions[conj_id]
        a = answers[conj_id]
        hard_items.append({
            "category": "conjunctive_debt",
            "id": conj_id,
            "shop": q['business_id'],
            "as_of_date": q['as_of_date'],
            "question": q['question'],
            "expected_answer": a['answer'],
            "expected_type": a['type']
        })

print(f"Loaded {len(hard_items)} verified hard questions across {len(set(x['category'] for x in hard_items))} categories.")

def check_match(val, exp, exp_type):
    if exp_type == "unanswerable":
        return val in (None, "abstain", "unanswerable")
    if exp is None:
        return val is None or val in ("abstain", "unanswerable")
    if exp_type == "number":
        try:
            return round(float(val)) == round(float(exp))
        except Exception:
            return False
    if exp_type == "percent":
        try:
            return abs(float(val) - float(exp)) < 0.1
        except Exception:
            return False
    if exp_type == "list":
        try:
            if not isinstance(val, (list, tuple)):
                return False
            if len(val) == len(exp):
                if all(isinstance(x, (int, float)) for x in exp):
                    return all(round(float(v)) == round(float(e)) for v, e in zip(val, exp))
                return set(str(x).strip() for x in val) == set(str(x).strip() for x in exp)
            return False
        except Exception:
            return False
    return str(val) == str(exp)

temporal_engine = TemporalEngine("train/calendar.csv")
planner = LabPlanner(temporal_engine, use_view_solvers=True, normalize_questions=True,
                     use_micro_canonicalizer=False, use_template_router=True)

print("=" * 85)
print(f"     COMPREHENSIVE HARD & COMPLEX TEST BATTERY ({len(hard_items)} Rigorous Questions)")
print("=" * 85)

correct = 0
wrong = 0
abstain = 0
total = len(hard_items)
latencies = []
results_log = []

for idx, item in enumerate(hard_items, 1):
    q_id = item['id']
    cat = item['category']
    shop = item['shop']
    as_of = item['as_of_date']
    text = item['question']
    exp = item['expected_answer']
    exp_t = item['expected_type']
    
    ws = get_workspace(shop)
    
    t0 = time.perf_counter()
    ans_type, val, conf, reason = planner.plan_and_execute(text, as_of, ws)
    dt = (time.perf_counter() - t0) * 1000
    latencies.append(dt)
    
    pred = {"type": ans_type if ans_type else "abstain", "answer": val}
    gt = {"type": exp_t, "answer": exp}
    score, status = evaluate_single_answer(pred, gt)
    
    if status == "correct":
        correct += 1
        verdict = "CORRECT"
    elif status == "abstain":
        abstain += 1
        verdict = "ABSTAIN"
    else:
        wrong += 1
        verdict = "WRONG"
        
    print(f"[{idx:2d}/{total}] [{verdict:7s}] ({dt:5.1f}ms) | {cat}")
    print(f"       Shop: {shop} | ID: {q_id}")
    print(f"       Q: \"{text}\"")
    print(f"       Result: {val} ({ans_type}) | Expected: {exp} ({exp_t})")
    print(f"       Reason: {reason}\n")
    
    results_log.append({
        "id": q_id,
        "category": cat,
        "shop": shop,
        "question": text,
        "result": val,
        "result_type": ans_type,
        "expected": exp,
        "expected_type": exp_t,
        "verdict": verdict,
        "latency_ms": dt,
        "reason": reason
    })

pa_score = (correct - wrong) / total

print("=" * 85)
print(f"RESULTS: {correct} CORRECT | {wrong} WRONG | {abstain} ABSTAIN | TOTAL: {total}")
print(f"ACCURACY (Correct / Total): {correct/total*100:.2f}%")
print(f"PENALIZED ACCURACY (PA = (C - W)/N): {pa_score:+.4f}")
print(f"AVERAGE LATENCY: {sum(latencies)/total:.1f}ms")
print("=" * 85)

with open("result/hard_battery_results.json", "w", encoding="utf-8") as f:
    json.dump({
        "metrics": {"total": total, "correct": correct, "wrong": wrong, "abstain": abstain, "PA": pa_score},
        "details": results_log
    }, f, ensure_ascii=False, indent=2)
print("Saved full report to result/hard_battery_results.json")
