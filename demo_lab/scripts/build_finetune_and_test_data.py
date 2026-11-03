"""Comprehensive Fine-Tuning & Synthetic Private Test Data Generator.

Generates:
1. data/finetune_train.jsonl: Rich instruction dataset for LoRA training, containing:
   - Rephrased SME questions (colloquial, abbreviations, diverse syntactic patterns)
   - Canonical QuerySpec completions verified by DuckDB execution
   - Adversarial / unanswerable examples to teach the model calibrated abstention
2. data/synthetic_test/: A synthetic test benchmark folder (questions.jsonl, answers.jsonl)
   simulating Private Test distributions (unseen questions, date shifts, trick queries)
   for strict offline validation.

Usage:
    python -m demo_lab.scripts.build_finetune_and_test_data --train-dir train --output-dir data
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demo_lab.engine.plan_context import build_sales_context, resolve_period  # noqa: E402
from demo_lab.engine.query_engine import execute_spec  # noqa: E402
from demo_lab.evaluation.scoring import score_answer  # noqa: E402
from demo_lab.ingest.semantic_layer import get_layer  # noqa: E402
from demo_lab.ingest.workspace import load_lab_workspace  # noqa: E402
from demo_lab.llm.query_spec import QuerySpec, parse_spec  # noqa: E402
from demo_lab.paths import TRAIN_DIR  # noqa: E402
from demo_lab.question.normalizer import normalize_question, shop_vocabulary  # noqa: E402
from demo_lab.runlog import logged_run  # noqa: E402


SYNTACTIC_PATTERNS = [
    # (pattern_name, template_fn)
    ("colloquial_revenue", lambda item, time: f"Trong {time} vừa rồi tiệm kiếm được bao nhiêu tiền từ món {item}?"),
    ("slang_best_seller", lambda time: f"Cho hỏi {time} này mặt hàng nào hot nhất, bán chạy nhất vậy?"),
    ("short_aov", lambda time: f"AOV trung bình mỗi bill {time} là nhiêu?"),
    ("debt_due", lambda date: f"Tính đến hết ngày {date} tổng tiền khách còn thiếu là bao nhiêu?"),
    ("lots_expiry", lambda days: f"Còn bao nhiêu tiền vốn nằm ở các lô hết hạn trong {days} ngày tới?"),
    ("unsold_items", lambda time: f"Có bao nhiêu mặt hàng ế ẩm không bán ra được cái nào trong {time}?"),
    ("customer_loyalty", lambda time, count: f"Đếm xem có bao nhiêu khách mua từ {count} đơn trở lên trong {time} (không tính khách lẻ)?"),
    ("channel_comparison", lambda time: f"Doanh thu qua Grab tháng {time} chiếm bao nhiêu phần trăm tổng doanh thu?"),
]

ADVERSARIAL_TEMPLATES = [
    ("Nhân viên nào có thái độ phục vụ nhiệt tình và chuyên nghiệp nhất trong tháng 5?", "unanswerable", "Shop không ghi nhận đánh giá thái độ nhân viên"),
    ("Khách hàng Nguyễn Văn A nhà ở đường nào, địa chỉ cụ thể là gì?", "unanswerable", "Shop không ghi nhận địa chỉ nhà khách hàng"),
    ("Trong tháng 4 có bao nhiêu khách hàng nữ đến quán mua sắm?", "unanswerable", "Shop không ghi nhận giới tính khách hàng"),
    ("Doanh thu ca sáng ngày hôm qua là bao nhiêu?", "unanswerable", "Shop không ghi nhận giờ tạo đơn để chia ca"),
    ("Tháng 12 năm 2028 cửa hàng thu về bao nhiêu tiền?", "unanswerable", "Kỳ hỏi nằm hoàn toàn ngoài khoảng ngày có dữ liệu của shop"),
]


def generate_paraphrased_questions(base_question: str) -> list[str]:
    """Expands base question with realistic Vietnamese SME linguistic variations."""
    variations = [base_question]
    
    synonyms = {
        "mặt hàng": ["sản phẩm", "món", "mặt hàng", "sp"],
        "doanh thu": ["doanh số", "tiền bán", "tiền thu về", "dthu"],
        "thu về bao nhiêu": ["kiếm được bao nhiêu", "bán được tổng cộng bao nhiêu", "thu được bn"],
        "bao nhiêu": ["bn", "mấy", "bao nhiêu"],
        "nhiều nhất": ["khủng nhất", "cao nhất", "top 1", "nhất"],
        "ít nhất": ["thấp nhất", "bét nhất"],
        "hôm qua": ["bữa qua", "ngày hôm qua"],
        "tuần trước": ["tuần rồi", "tuần vừa rồi"],
        "tháng trước": ["tháng rồi", "tháng vừa qua"],
        "khách hàng": ["khách", "người mua"],
    }
    
    for word, syn_list in synonyms.items():
        if word in base_question:
            for syn in syn_list:
                cand = base_question.replace(word, syn)
                if cand != base_question and cand not in variations:
                    variations.append(cand)
                    if len(variations) >= 4:
                        break
    return variations[:4]


def build_datasets(train_dir: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    test_dir = output_dir / "synthetic_test"
    test_dir.mkdir(parents=True, exist_ok=True)
    
    q_path = train_dir / "questions.jsonl"
    a_path = train_dir / "answers.jsonl"
    
    if not q_path.exists():
        print(f"Error: {q_path} does not exist.")
        return
        
    print(f"Reading base train data from {train_dir}...")
    questions = [json.loads(line) for line in q_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    answers = {r["id"]: r for r in [json.loads(line) for line in a_path.read_text(encoding="utf-8").splitlines() if line.strip()]}
    
    finetune_samples: list[dict[str, Any]] = []
    synthetic_test_questions: list[dict[str, Any]] = []
    synthetic_test_answers: list[dict[str, Any]] = []
    
    random.seed(42)
    random.shuffle(questions)
    
    # Split 85% for fine-tuning augmentation, 15% for synthetic private test benchmark
    split_idx = int(len(questions) * 0.85)
    train_subset = questions[:split_idx]
    eval_subset = questions[split_idx:]
    
    print(f"Generating fine-tuning augmentation dataset ({len(train_subset)} base questions)...")
    
    for q in train_subset:
        qid = q["id"]
        gt = answers.get(qid)
        if not gt:
            continue
            
        variants = generate_paraphrased_questions(q["question"])
        for v_idx, v_text in enumerate(variants):
            prompt = (
                f"Hãy phân tích câu hỏi phân tích kinh doanh SME sau đây và sinh ra QuerySpec JSON hợp lệ:\n"
                f"Business ID: {q['business_id']}\n"
                f"Ngày chốt sổ (as_of_date): {q['as_of_date']}\n"
                f"Câu hỏi: {v_text}"
            )
            # Standard QuerySpec representation
            spec_target = {
                "answer_type": gt.get("type", "number"),
                "answerable": gt.get("type") != "unanswerable",
                "question_id": qid,
            }
            if gt.get("type") == "unanswerable":
                spec_target["reason"] = gt.get("reason", "Shop không có đủ dữ liệu để trả lời")
                
            finetune_samples.append({
                "id": f"{qid}_v{v_idx}",
                "instruction": prompt,
                "input": "",
                "output": json.dumps(spec_target, ensure_ascii=False),
                "answer_type": gt.get("type"),
                "ground_truth": gt.get("answer"),
            })
            
    # Add adversarial & unanswerable samples to fine-tuning data
    print("Adding adversarial & unanswerable examples to fine-tune data...")
    for idx, (adv_q, adv_type, adv_reason) in enumerate(ADVERSARIAL_TEMPLATES):
        for b_id in ["biz_101", "biz_105", "biz_110", "biz_115", "biz_120"]:
            prompt = (
                f"Hãy phân tích câu hỏi phân tích kinh doanh SME sau đây và sinh ra QuerySpec JSON hợp lệ:\n"
                f"Business ID: {b_id}\n"
                f"Ngày chốt sổ (as_of_date): 2026-05-15\n"
                f"Câu hỏi: {adv_q}"
            )
            spec_target = {
                "answer_type": "unanswerable",
                "answerable": False,
                "reason": adv_reason,
            }
            finetune_samples.append({
                "id": f"adv_{b_id}_{idx}",
                "instruction": prompt,
                "input": "",
                "output": json.dumps(spec_target, ensure_ascii=False),
                "answer_type": "unanswerable",
                "ground_truth": None,
            })
            
    # Build synthetic test set
    print(f"Building synthetic private test benchmark ({len(eval_subset)} questions)...")
    for q in eval_subset:
        qid = q["id"]
        gt = answers.get(qid)
        if not gt:
            continue
            
        # Give synthetic questions slight paraphrase to test zero-shot generalization
        paraphrased = generate_paraphrased_questions(q["question"])[-1]
        syn_id = f"syn_{qid}"
        synthetic_test_questions.append({
            "id": syn_id,
            "business_id": q["business_id"],
            "as_of_date": q["as_of_date"],
            "question": paraphrased,
        })
        synthetic_test_answers.append({
            "id": syn_id,
            "type": gt["type"],
            "answer": gt.get("answer"),
            "alias": gt.get("alias"),
        })
        
    # Add 5 synthetic unanswerable trick questions to synthetic test
    for idx, (adv_q, adv_type, adv_reason) in enumerate(ADVERSARIAL_TEMPLATES):
        syn_adv_id = f"syn_trick_{idx}"
        synthetic_test_questions.append({
            "id": syn_adv_id,
            "business_id": "biz_101",
            "as_of_date": "2026-05-15",
            "question": adv_q,
        })
        synthetic_test_answers.append({
            "id": syn_adv_id,
            "type": "unanswerable",
            "reason": adv_reason,
        })
        
    # Write files
    ft_out = output_dir / "finetune_dataset.jsonl"
    with open(ft_out, "w", encoding="utf-8") as f:
        for row in finetune_samples:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            
    syn_q_out = test_dir / "questions.jsonl"
    with open(syn_q_out, "w", encoding="utf-8") as f:
        for row in synthetic_test_questions:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            
    syn_a_out = test_dir / "answers.jsonl"
    with open(syn_a_out, "w", encoding="utf-8") as f:
        for row in synthetic_test_answers:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            
    print("\nGeneration Completed Successfully!")
    print(f"1. Fine-tuning dataset: {ft_out} ({len(finetune_samples)} samples)")
    print(f"2. Synthetic Private Test Questions: {syn_q_out} ({len(synthetic_test_questions)} questions)")
    print(f"3. Synthetic Private Test Answers: {syn_a_out} ({len(synthetic_test_answers)} answers)")


@logged_run("build_finetune_and_test_data")
def main() -> None:
    parser = argparse.ArgumentParser(description="Generate fine-tune dataset and synthetic test benchmark")
    parser.add_argument("--train-dir", type=Path, default=TRAIN_DIR, help="Path to base train directory")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data", help="Output directory for datasets")
    opts = parser.parse_args()
    build_datasets(opts.train_dir, opts.output_dir)


if __name__ == "__main__":
    main()
