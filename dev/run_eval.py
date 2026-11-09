import json
import argparse
from pathlib import Path
from app.config import PROJECT_ROOT, DATA_TRAIN_DIR, RESULT_DIR
from app.evaluation.scorer import compute_pa_metrics
from app.main import run_pipeline

def evaluate(business_id=None, limit=None):
    pred_file = RESULT_DIR / "eval_submission.jsonl"
    
    # 1. Run pipeline
    print("Running pipeline on train set...")
    run_pipeline(
        split="train",
        limit=limit,
        business_id=business_id,
        output_file=pred_file
    )

    # 2. Load predictions
    with open(pred_file, "r", encoding="utf-8") as f:
        preds = [json.loads(line) for line in f]

    # 3. Load ground truth
    gt_file = DATA_TRAIN_DIR / "answers.jsonl"
    with open(gt_file, "r", encoding="utf-8") as f:
        all_gt = [json.loads(line) for line in f]

    if business_id:
        with open(DATA_TRAIN_DIR / "questions.jsonl", "r", encoding="utf-8") as f:
            q_biz_map = {json.loads(line)["id"]: json.loads(line)["business_id"] for line in f}
        all_gt = [gt for gt in all_gt if q_biz_map.get(gt["id"]) == business_id]

    if limit:
        pred_ids = {p["id"] for p in preds}
        all_gt = [gt for gt in all_gt if gt["id"] in pred_ids]

    # 4. Compute metrics
    metrics = compute_pa_metrics(preds, all_gt)
    print("\n=======================================================")
    print("               EVALUATION BENCHMARK REPORT             ")
    print("=======================================================")
    print(f"Total Evaluated Questions: {metrics['Total']}")
    print(f"Correct (+1):              {metrics['Correct']} ({metrics['Correct']/metrics['Total']*100:.1f}%)")
    print(f"Incorrect (-1):            {metrics['Incorrect']} ({metrics['Incorrect']/metrics['Total']*100:.1f}%)")
    print(f"Abstain (0):               {metrics['Abstain']} ({metrics['Abstain']/metrics['Total']*100:.1f}%)")
    print(f"Coverage:                  {metrics['Coverage']*100:.1f}%")
    print(f"Answer Accuracy:           {metrics['Accuracy']*100:.1f}%")
    print(f"PENALIZED ACCURACY (PA):   {metrics['PA']:.4f}")
    print("=======================================================")
    print("\nBreakdown By Target Type:")
    for t, stat in metrics["ByType"].items():
        sub_total = stat["total"]
        sub_c = stat["correct"]
        sub_i = stat["incorrect"]
        sub_a = stat["abstain"]
        sub_pa = (sub_c - sub_i) / sub_total if sub_total > 0 else 0
        print(f"  {t:<14} | Total: {sub_total:>4} | Correct: {sub_c:>4} | Wrong: {sub_i:>4} | Abstain: {sub_a:>4} | PA: {sub_pa:+.4f}")
    print("=======================================================\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--business-id", type=str, default="biz_102")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    evaluate(business_id=args.business_id, limit=args.limit)
