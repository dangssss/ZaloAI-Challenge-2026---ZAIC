"""
VERA-SQL Lite / DataMate 2.0: SFT Dataset Generator (Round 2)
=============================================================
Transforms training questions into Structured Query Plans (Text-to-Plan/Text-to-SQL)
instead of guessing raw arithmetic sums.
"""

import os
import sys
import json
from pathlib import Path
from typing import Dict, Any, List, Optional

# Add project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from app.config import PROJECT_ROOT, DATA_TRAIN_DIR
from app.ingestion import get_workspace, strip_accents
from app.planner import detect_expected_type
from app.temporal import TemporalEngine
from app.schema_resolver import LitESchemaResolver

def generate_round2_dataset(output_path: Optional[Path] = None):
    if output_path is None:
        output_path = PROJECT_ROOT / "app" / "training" / "sft_round2_plan_dataset.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(DATA_TRAIN_DIR / "questions.jsonl", "r", encoding="utf-8") as f:
        questions = [json.loads(line) for line in f]
    with open(DATA_TRAIN_DIR / "answers.jsonl", "r", encoding="utf-8") as f:
        answers = {json.loads(line)["id"]: json.loads(line) for line in f}

    te = TemporalEngine()
    print(f"=== Generating SFT Round 2 (Text-to-Plan) from {len(questions)} questions ===")
    samples = []
    workspaces = {}
    resolvers = {}

    for idx, q in enumerate(questions):
        qid = q["id"]
        biz_id = q["business_id"]
        qu_text = q["question"]
        as_of = q["as_of_date"]
        gt = answers.get(qid)
        if not gt:
            continue

        try:
            if biz_id not in workspaces:
                workspaces[biz_id] = get_workspace(biz_id, is_test=False)
                resolvers[biz_id] = LitESchemaResolver(workspaces[biz_id])
            ws = workspaces[biz_id]
            resolver = resolvers[biz_id]
            relevant_schema = resolver.retrieve_relevant_schema(qu_text, top_k_tables=4)
            expected_type = gt.get("type", detect_expected_type(qu_text))
            time_scope = te.resolve(qu_text, as_of)

            # Determine canonical intent
            q_clean = strip_accents(qu_text.lower())
            if expected_type == "unanswerable":
                intent = "unanswerable"
            elif any(k in q_clean for k in ["nhap_hang", "phieu_nhap", "mua_hang"]):
                intent = "purchase_analysis"
            elif any(k in q_clean for k in ["so_no", "cong_no", "con_no"]):
                intent = "debt_analysis"
            elif any(k in q_clean for k in ["ton_kho", "the_kho"]):
                intent = "inventory_analysis"
            elif any(k in q_clean for k in ["nhan_vien", "tho"]):
                intent = "staff_analysis"
            elif any(k in q_clean for k in ["khach_hang", "khach", "ai_mua"]):
                intent = "customer_ranking"
            elif expected_type == "percent":
                intent = "percentage_or_growth_rate"
            elif expected_type == "date":
                intent = "temporal_extreme"
            elif any(k in q_clean for k in ["so_don", "may_don", "bao_nhieu_don"]):
                intent = "order_count"
            else:
                intent = "revenue_analysis"

            prompt_user = (
                f"Doanh nghiệp: {biz_id}\n"
                f"Ngày tham chiếu (as_of_date): {as_of}\n"
                f"Các bảng liên quan: {list(relevant_schema.keys())}\n"
                f"Schema liên quan: {json.dumps(relevant_schema, ensure_ascii=False)}\n"
                f"Câu hỏi: {qu_text}"
            )

            plan_completion = {
                "intent": intent,
                "expected_type": expected_type,
                "target_table": list(relevant_schema.keys())[0] if relevant_schema else "sales",
                "time_filter": {
                    "start_date": time_scope.start_date,
                    "end_date": time_scope.end_date
                },
                "is_unanswerable": (expected_type == "unanswerable")
            }

            sample = {
                "messages": [
                    {
                        "role": "system",
                        "content": "Bạn là chuyên gia phân tích dữ liệu DataMate. Phân tích câu hỏi tiếng Việt của doanh nghiệp SME và sinh Typed Query Plan chuẩn JSON để DuckDB thực thi."
                    },
                    {"role": "user", "content": prompt_user},
                    {"role": "assistant", "content": json.dumps(plan_completion, ensure_ascii=False)}
                ]
            }
            samples.append(sample)
        except Exception:
            pass

        if (idx + 1) % 500 == 0:
            print(f"Processed {idx + 1}/{len(questions)} ({len(samples)} valid samples)...")

    with open(output_path, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    print(f"\n[DONE] SFT Round 2 dataset generated: {len(samples)} samples saved to {output_path}")

if __name__ == "__main__":
    generate_round2_dataset()
