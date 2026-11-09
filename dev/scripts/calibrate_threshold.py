import json
import sys
sys.path.insert(0, '.')
from app.config import DATA_TRAIN_DIR, RESULT_DIR
from app.evaluation.scorer import compute_pa_metrics
from app.main import run_pipeline

def run_calibration(business_ids=["biz_101", "biz_102", "biz_103"]):
    print(f"=== CALIBRATING CONFIDENCE THRESHOLD on {business_ids} ===")
    
    # Run pipeline with raw confidences logged
    pred_file = RESULT_DIR / "calib_raw_preds.jsonl"
    
    # Load all GT
    gt_file = DATA_TRAIN_DIR / "answers.jsonl"
    with open(gt_file, "r", encoding="utf-8") as f:
        all_gt = {gt["id"]: gt for gt in [json.loads(line) for line in f]}
    
    q_file = DATA_TRAIN_DIR / "questions.jsonl"
    selected_qids = set()
    for line in open(q_file, encoding="utf-8"):
        q = json.loads(line)
        if q["business_id"] in business_ids:
            selected_qids.add(q["id"])
            
    filtered_gt = [all_gt[qid] for qid in selected_qids if qid in all_gt]
    print(f"Total benchmark questions in test businesses: {len(filtered_gt)}")
    
    # We will test thresholds: [0.50, 0.60, 0.70, 0.80, 0.90]
    # For each, we run the pipeline with that threshold
    from app.decision import DecisionController
    import app.config as config
    
    best_pa = -1.0
    best_th = 0.55
    
    for th in [0.50, 0.60, 0.70, 0.80, 0.90]:
        config.CONFIDENCE_THRESHOLD = th
        out_f = RESULT_DIR / f"calib_preds_th_{int(th*100)}.jsonl"
        
        # Run across all selected businesses
        all_preds = []
        for biz_id in business_ids:
            b_out = RESULT_DIR / f"temp_{biz_id}.jsonl"
            run_pipeline("train", business_id=biz_id, output_file=b_out)
            for line in open(b_out, encoding="utf-8"):
                all_preds.append(json.loads(line))
                
        metrics = compute_pa_metrics(all_preds, filtered_gt)
        print(f"\n--- Threshold: {th:.2f} ---")
        print(f"  PA:        {metrics['PA']:+.4f}")
        print(f"  Accuracy:  {metrics['Accuracy']*100:.1f}%")
        print(f"  Coverage:  {metrics['Coverage']*100:.1f}%")
        print(f"  Correct:   {metrics['Correct']} | Wrong: {metrics['Incorrect']} | Abstain: {metrics['Abstain']}")
        
        if metrics['PA'] > best_pa:
            best_pa = metrics['PA']
            best_th = th
            
    print(f"\n>>> OPTIMAL CONFIDENCE THRESHOLD: {best_th:.2f} with PA = {best_pa:+.4f} <<<")

if __name__ == '__main__':
    run_calibration()
