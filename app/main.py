import os
import sys
import time
import json
import argparse
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import PROJECT_ROOT, DATA_TRAIN_DIR, DATA_TEST_DIR, RESULT_DIR, LOGS_DIR
from app.ingestion import get_workspace
from app.temporal import TemporalEngine
from app.planner import SemanticPlanner
from app.decision import DecisionController
from app.output import OutputFormatter

def run_pipeline(
    split: str = "train",
    limit: Optional[int] = None,
    business_id: Optional[str] = None,
    output_file: Optional[Path] = None,
    log_dir: Optional[Path] = None,
    use_llm: bool = False
):
    start_time = time.time()
    
    # 1. Determine input directory
    is_test = (split == "public_test")
    base_dir = DATA_TEST_DIR if is_test else DATA_TRAIN_DIR
    q_file = base_dir / "questions.jsonl"
    
    if output_file is None:
        output_file = RESULT_DIR / "submission.jsonl"
    if log_dir is None:
        log_dir = LOGS_DIR
    
    output_file.parent.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"=== VERA-SQL Lite Pipeline Startup ===")
    print(f"Split: {split}")
    print(f"Questions source: {q_file}")
    print(f"Output destination: {output_file}")
    print(f"Logs destination: {log_dir}")

    # 2. Load questions
    with open(q_file, "r", encoding="utf-8") as f:
        questions = [json.loads(line) for line in f]

    if business_id:
        questions = [q for q in questions if q.get("business_id") == business_id]
        print(f"Filtered for business {business_id}: {len(questions)} questions")
        
    if limit:
        questions = questions[:limit]
        print(f"Limited execution to: {len(questions)} questions")

    # 3. Initialize Engines
    cal_path = str(base_dir / "calendar.csv")
    temporal_engine = TemporalEngine(cal_path)
    
    llm_client = None
    if use_llm:
        from app.llm_client import LocalLLMClient
        llm_client = LocalLLMClient()
        llm_client.load_if_available()

    planner = SemanticPlanner(temporal_engine, llm_client=llm_client)
    decision_controller = DecisionController()

    # 4. Process questions
    results = []
    processed_count = 0
    
    with open(output_file, "w", encoding="utf-8") as out_fp:
        for idx, q in enumerate(questions):
            q_start = time.time()
            qid = q["id"]
            biz_id = q["business_id"]
            qu_text = q["question"]
            as_of = q["as_of_date"]

            try:
                ws = get_workspace(biz_id, is_test=is_test)
                ans_type, raw_val, confidence, reason = planner.plan_and_execute(qu_text, as_of, ws)
                decision = decision_controller.decide(qid, ans_type, raw_val, confidence, reason)
            except Exception as e:
                # Safe fallback to abstain on unexpected error
                decision = OutputFormatter.format(qid, "abstain", None)
                reason = f"Runtime error: {str(e)}"
                confidence = 0.0

            q_elapsed = time.time() - q_start

            # Write incremental submission line
            out_fp.write(json.dumps(decision, ensure_ascii=False) + "\n")
            out_fp.flush()

            # Write question log (Competition Requirement)
            log_entry = {
                "question_id": qid,
                "business_id": biz_id,
                "as_of_date": as_of,
                "question": qu_text,
                "decision": decision,
                "confidence": round(confidence, 4),
                "reason": reason,
                "elapsed_seconds": round(q_elapsed, 4)
            }
            log_path = log_dir / f"{qid}.json"
            try:
                with open(log_path, "w", encoding="utf-8") as lfp:
                    json.dump(log_entry, lfp, ensure_ascii=False, indent=2)
            except Exception:
                pass

            results.append(decision)
            processed_count += 1

            if processed_count % 50 == 0 or processed_count == len(questions):
                rate = processed_count / (time.time() - start_time)
                print(f"[{processed_count}/{len(questions)}] processed ({rate:.1f} q/s) | Last: {qid} -> {decision.get('type')}")

    total_time = time.time() - start_time
    print(f"\nPipeline finished: {processed_count} questions processed in {total_time:.2f}s (avg {total_time/max(1, processed_count):.3f}s/q)")
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="VERA-SQL Lite Runner")
    parser.add_argument("--split", type=str, default="train", choices=["train", "public_test"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--business-id", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--use-llm", action="store_true", default=False, help="Enable local Qwen LoRA fallback for unhandled queries")
    args = parser.parse_args()

    out_p = Path(args.output) if args.output else None
    run_pipeline(
        split=args.split,
        limit=args.limit,
        business_id=args.business_id,
        output_file=out_p,
        use_llm=args.use_llm
    )
