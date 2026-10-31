"""Rejection Sampling Fine-Tuning (RFT) Data Generator for DataMate LLM Branch.

Algorithm:
1. Load train questions and ground truth answers.
2. For each question (especially those where LLM failed or P0 abstains):
   - Generate N candidate QuerySpecs using temperature sampling.
   - Execute each candidate spec against the real shop DuckDB engine (via execute_spec).
   - Check if execution output matches the ground truth answer (via match_answer).
   - Sanity guard: Verify that metric and answer_type align with question keywords
     (preventing false positives on 0, 1, or boolean questions).
   - Augment with paraphrased questions to prevent overfitting to train phrasing.
3. Export verified (Prompt, QuerySpec) pairs into JSONL ready for Unsloth / HuggingFace LoRA fine-tuning.

Usage:
    python -m demo_lab.scripts.rejection_sample_rft --split train --candidates 8 --output train/rft_lora_dataset.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demo_lab.engine.plan_context import build_sales_context, resolve_period  # noqa: E402
from demo_lab.engine.query_engine import execute_spec  # noqa: E402
from demo_lab.evaluation.scoring import score_answer  # noqa: E402
from demo_lab.guard.answer_guard import check  # noqa: E402
from demo_lab.ingest.semantic_layer import get_layer  # noqa: E402
from demo_lab.ingest.workspace import get_lab_workspace, load_lab_workspace  # noqa: E402
from demo_lab.llm.local_model import LocalModel, MODELS, DEFAULT_MODEL  # noqa: E402
from demo_lab.llm.query_parser import QueryParser  # noqa: E402
from demo_lab.llm.query_spec import QuerySpec, parse_spec  # noqa: E402
from demo_lab.paths import TRAIN_DIR  # noqa: E402
from demo_lab.question.normalizer import normalize_question, shop_vocabulary  # noqa: E402


def validate_spec_sanity(question_text: str, spec: QuerySpec, answer_type: str, ground_truth: Any) -> bool:
    """Filter out spurious alignments / false positives.
    
    A candidate spec might accidentally produce the right answer (e.g. 0 or False),
    even if the metric or filters are completely wrong. This guard validates
    that the generated spec is semantically consistent with the question.
    """
    q_lower = question_text.lower()
    
    # 1. Type consistency
    if spec.answer_type != answer_type:
        return False
        
    # 2. Metric consistency
    metric = spec.measure.metric or ""
    if any(k in q_lower for k in ["doanh thu", "thu ve", "tien ban", "kiem duoc"]):
        if metric and metric not in {"revenue", "avg_order_value", "gross_profit"}:
            return False
    if any(k in q_lower for k in ["no", "con no", "tra no", "thu no"]):
        if metric and not metric.startswith("debt"):
            return False
    if any(k in q_lower for k in ["het han", "han dung", "lo thuoc"]):
        if metric and not any(k in metric for k in ["expiry", "stock"]):
            return False
            
    # 3. Superlative consistency
    if any(k in q_lower for k in ["nhat", "nhut", "top 1"]):
        if spec.operation not in {"argmax", "argmin", "top_k"}:
            return False
            
    return True


def generate_paraphrases(question: str) -> list[str]:
    """Generate simple semantic paraphrases to train LoRA against linguistic drift on Private Test."""
    variants = [question]
    # Synonym replacements for SME terms
    replacements = [
        ("mặt hàng", "sản phẩm"),
        ("sản phẩm", "món"),
        ("doanh thu", "doanh số"),
        ("thu về", "kiếm được"),
        ("khách hàng", "khách"),
        ("hôm qua", "bữa qua"),
        ("tuần trước", "tuần rồi"),
        ("tháng trước", "tháng rồi"),
        ("nhiều nhất", "khủng nhất"),
        ("ít nhất", "thấp nhất"),
    ]
    for src, tgt in replacements:
        if src in question:
            variant = question.replace(src, tgt)
            if variant != question:
                variants.append(variant)
    return list(dict.fromkeys(variants))[:3]


def run_rejection_sampling(
    split_dir: Path,
    output_path: Path,
    model_name: str = "Qwen3-4B-4bit",
    candidates_per_q: int = 8,
    limit: Optional[int] = None,
    backend: str = "auto",
    vllm_url: Optional[str] = None,
) -> None:
    print(f"Loading questions from {split_dir}...")
    questions_file = split_dir / "questions.jsonl"
    answers_file = split_dir / "answers.jsonl"
    
    questions = [json.loads(line) for line in questions_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    answers = {row["id"]: row for row in [json.loads(line) for line in answers_file.read_text(encoding="utf-8").splitlines() if line.strip()]}
    
    if limit:
        questions = questions[:limit]
        
    print(f"Total questions to process: {len(questions)}")
    print(f"Initializing model {model_name} (backend={backend})...")
    
    cfg = dict(MODELS.get(model_name, MODELS[DEFAULT_MODEL]))
    cfg["backend"] = backend
    if vllm_url:
        cfg["vllm_url"] = vllm_url
    model = LocalModel(**cfg)
    model.load()
    parser = QueryParser(model=model)
    
    verified_dataset: list[dict[str, Any]] = []
    success_count = 0
    total_candidates_evaluated = 0
    
    for idx, q in enumerate(questions, 1):
        qid = q["id"]
        gt = answers.get(qid)
        if not gt:
            continue
            
        gt_type = gt.get("type", "number")
        gt_value = gt.get("value")
        
        ws = load_lab_workspace(q["business_id"], split_dir / "data")
        vocab = shop_vocabulary(ws)
        normalized = normalize_question(q["question"], protected=vocab).text
        layer = get_layer(ws)
        
        # Build prompt once for the question
        prompt_text = parser.prompt(layer, normalized, q["as_of_date"])
        
        found_spec = None
        
        # Attempt greedy parse first
        try:
            parsed = parser.parse(layer, normalized, q["as_of_date"])
            pred, status = execute_spec(q, parsed["spec"], ws, parser)
            pred, verdict = check(pred, q["question"], ws)
            score, label = score_answer(pred, gt)
            if verdict == "ok" and label == "correct" and validate_spec_sanity(q["question"], parsed["spec"], gt_type, gt_value):
                found_spec = parsed["raw"]
        except Exception:
            pass
            
        # If greedy didn't match ground truth, sample candidate specs
        if not found_spec:
            for c_idx in range(candidates_per_q):
                total_candidates_evaluated += 1
                try:
                    # In local_model.py, sampling with temperature > 0 generates variations
                    raw_spec_text, _, _, _ = model.generate(prompt_text)
                    spec, errors = parse_spec(raw_spec_text, layer, vocab)
                    if errors or not spec:
                        continue
                        
                    pred, status = execute_spec(q, spec, ws, parser)
                    pred, verdict = check(pred, q["question"], ws)
                    score, label = score_answer(pred, gt)
                    if verdict == "ok" and label == "correct" and validate_spec_sanity(q["question"], spec, gt_type, gt_value):
                        found_spec = raw_spec_text
                        break
                except Exception:
                    continue
                    
        if found_spec:
            success_count += 1
            # Add base sample
            verified_dataset.append({
                "id": qid,
                "business_id": q["business_id"],
                "question": q["question"],
                "as_of_date": q["as_of_date"],
                "prompt": prompt_text,
                "completion": found_spec,
                "ground_truth_type": gt_type,
                "ground_truth_value": gt_value,
            })
            
            # Paraphrase augmentation for Private Test robustness
            for alt_q in generate_paraphrases(q["question"])[1:]:
                alt_norm = normalize_question(alt_q, protected=vocab).text
                alt_prompt = parser.prompt(layer, alt_norm, q["as_of_date"])
                verified_dataset.append({
                    "id": f"{qid}_aug",
                    "business_id": q["business_id"],
                    "question": alt_q,
                    "as_of_date": q["as_of_date"],
                    "prompt": alt_prompt,
                    "completion": found_spec,
                    "ground_truth_type": gt_type,
                    "ground_truth_value": gt_value,
                })
                
        if idx % 10 == 0 or idx == len(questions):
            print(f"[{idx}/{len(questions)}] Verified: {success_count}/{idx} questions (Total samples with aug: {len(verified_dataset)})")
            
    # Save output dataset
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for row in verified_dataset:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            
    print(f"\nDone! Exported {len(verified_dataset)} verified training samples to {output_path}")


def main() -> None:
    args = argparse.ArgumentParser(description="Rejection Sampling Fine-Tuning Data Synthesizer")
    args.add_argument("--split-dir", type=Path, default=TRAIN_DIR, help="Path to train directory")
    args.add_argument("--output", type=Path, default=ROOT / "data" / "rft_lora_train.jsonl", help="Output path for LoRA dataset")
    args.add_argument("--model", default="Qwen3-4B-4bit", choices=sorted(MODELS), help="Model to generate candidate specs")
    args.add_argument("--candidates", type=int, default=8, help="Number of candidate specs per failed question")
    args.add_argument("--limit", type=int, default=None, help="Limit number of questions to process")
    args.add_argument("--backend", default="auto", choices=["auto", "vllm", "vllm_api", "hf"],
                      help="Inference engine backend: vllm, vllm_api, or hf")
    args.add_argument("--vllm-url", type=str, default=None, help="URL of external vLLM API server")
    
    opts = args.parse_args()
    run_rejection_sampling(
        split_dir=opts.split_dir,
        output_path=opts.output,
        model_name=opts.model,
        candidates_per_q=opts.candidates,
        limit=opts.limit,
        backend=opts.backend,
        vllm_url=opts.vllm_url,
    )


if __name__ == "__main__":
    main()
