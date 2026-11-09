import json
import sys
sys.path.insert(0, 'D:/THIZALO')
from app.config import DATA_TRAIN_DIR
from app.ingestion import get_workspace
from app.planner import SemanticPlanner
from app.evaluation.scorer import evaluate_single_answer
from app.llm_client import LocalLLMClient

print("Initializing LocalLLMClient and SemanticPlanner...")
client = LocalLLMClient('D:/THIZALO/app/models/qwen_lora')
client.load_if_available()
planner = SemanticPlanner()

gt_map = {g['id']: g for g in [json.loads(l) for l in open(DATA_TRAIN_DIR / 'answers.jsonl', encoding='utf-8')]}
questions = [json.loads(l) for l in open(DATA_TRAIN_DIR / 'questions.jsonl', encoding='utf-8') if json.loads(l)['business_id'] in ['biz_101', 'biz_102', 'biz_103', 'biz_104']]

abstained_or_wrong = []

for q in questions:
    ws = get_workspace(q['business_id'], False)
    ans_t, val, conf, reason = planner.plan_and_execute(q['question'], q['as_of_date'], ws)
    gt = gt_map.get(q['id'])
    
    if ans_t == 'abstain' or conf < 0.90:
        abstained_or_wrong.append((q, gt, ws, 'abstain'))

print(f"Total abstained questions: {len(abstained_or_wrong)}")

# Test LLM on first 10 abstained questions
print("\n--- Testing LLM Plan on sample abstained questions ---")
for q, gt, ws, status in abstained_or_wrong[:10]:
    schema_summary = {tbl: [c for c in df.columns if not c.startswith('_')][:10] for tbl, df in ws.tables.items()}
    plan = client.predict_typed_ir(
        question=q['question'],
        business_id=q['business_id'],
        as_of_date=q['as_of_date'],
        table_names=list(ws.tables.keys()),
        schema_summary=schema_summary
    )
    print(f"\nQ ID: {q['id']} ({q['business_id']})")
    print(f"Question: {q['question']}")
    print(f"Ground Truth: {gt}")
    print(f"LLM Plan: {plan}")
