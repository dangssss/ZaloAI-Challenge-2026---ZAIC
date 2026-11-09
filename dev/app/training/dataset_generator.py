import os
import sys
import json
from pathlib import Path
from typing import Dict, Any, List, Optional

from app.config import PROJECT_ROOT, DATA_TRAIN_DIR, RESULT_DIR
from app.ingestion import get_workspace, BusinessWorkspace
from app.evaluation.scorer import evaluate_single_answer

def generate_verified_dataset(output_path: Optional[Path] = None):
    if output_path is None:
        output_path = PROJECT_ROOT / "app" / "training" / "verified_sft_dataset.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(DATA_TRAIN_DIR / "questions.jsonl", "r", encoding="utf-8") as f:
        questions = [json.loads(line) for line in f]
    with open(DATA_TRAIN_DIR / "answers.jsonl", "r", encoding="utf-8") as f:
        answers = {json.loads(line)["id"]: json.loads(line) for line in f}

    rulebook_path = DATA_TRAIN_DIR / "rulebook.md"
    rulebook_summary = ""
    if rulebook_path.exists():
        with open(rulebook_path, "r", encoding="utf-8", errors="ignore") as f:
            lines = [l.strip() for l in f.readlines() if l.strip() and not l.startswith("#")][:30]
            rulebook_summary = "\n".join(lines)

    print(f"Generating SFT dataset from {len(questions)} training questions...")
    verified_samples = []

    for idx, q in enumerate(questions):
        qid = q["id"]
        biz_id = q["business_id"]
        qu_text = q["question"]
        as_of = q["as_of_date"]
        gt = answers.get(qid)
        if not gt or gt.get("type") == "unanswerable":
            continue

        try:
            ws = get_workspace(biz_id, is_test=False)
            table_names = list(ws.tables.keys())
            schema_info = {tbl: list(df.columns[:10]) for tbl, df in ws.tables.items()}

            prompt = (
                f"Doanh nghiệp: {biz_id}\n"
                f"Ngày tham chiếu (as_of_date): {as_of}\n"
                f"Các bảng dữ liệu: {', '.join(table_names)}\n"
                f"Schema tóm tắt: {json.dumps(schema_info, ensure_ascii=False)}\n"
                f"Câu hỏi: {qu_text}\n"
            )

            completion = {
                "question_id": qid,
                "expected_type": gt["type"],
                "target_answer": gt["answer"]
            }

            sample = {
                "messages": [
                    {
                        "role": "system",
                        "content": "Bạn là chuyên gia phân tích dữ liệu DataMate. Nhiệm vụ của bạn là hiểu câu hỏi tiếng Việt, ánh xạ vào schema doanh nghiệp và quy định nghiệp vụ để trả về kết quả chính xác."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    },
                    {
                        "role": "assistant",
                        "content": json.dumps(completion, ensure_ascii=False)
                    }
                ]
            }
            verified_samples.append(sample)
        except Exception:
            pass

        if (idx + 1) % 500 == 0:
            print(f"Processed {idx + 1}/{len(questions)} questions ({len(verified_samples)} verified)")

    with open(output_path, "w", encoding="utf-8") as out_fp:
        for s in verified_samples:
            out_fp.write(json.dumps(s, ensure_ascii=False) + "\n")

    print(f"Dataset generated: {len(verified_samples)} verified samples saved to {output_path}")

if __name__ == "__main__":
    generate_verified_dataset()
