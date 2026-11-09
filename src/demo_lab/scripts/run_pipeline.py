"""Run the whole pipeline on a split of train/ and score it (see evaluation/runner.py).

    python src/demo_lab/scripts/run_pipeline.py --split train --limit 300 --policy llm_first
    python src/demo_lab/scripts/run_pipeline.py --split validation --policy router     # aggregates only
    python src/demo_lab/scripts/run_pipeline.py --split validation --lora-path models/<name>
    python src/demo_lab/scripts/run_pipeline.py --split validation --no-lora
    python src/demo_lab/scripts/run_pipeline.py --split validation --backend vllm_api --vllm-url http://localhost:8000/v1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from demo_lab.evaluation.runner import run_split  # noqa: E402
from demo_lab.evaluation.runs import SPLITS  # noqa: E402
from demo_lab.llm.local_model import BACKENDS, DEFAULT_BACKEND, DEFAULT_MODEL, MODELS  # noqa: E402
from demo_lab.pipeline import DEFAULT_LORA, POLICIES, WORKERS, build_pipeline, load_model  # noqa: E402
from demo_lab.runlog import current, logged_run  # noqa: E402


@logged_run("run_pipeline")
def main() -> None:
    args = argparse.ArgumentParser(description="Run evaluation pipeline on a data split")
    args.add_argument("--split", default="train", choices=["train", *SPLITS])
    args.add_argument("--limit", type=int, default=None)
    args.add_argument("--synthetic", type=Path, default=None,
                      help="score a folder of scripts/synth_questions.py (questions.jsonl, answers.jsonl) instead of the split")
    args.add_argument("--policy", default="router", choices=POLICIES)
    args.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(MODELS))
    args.add_argument("--lora-path", type=Path, default=DEFAULT_LORA,
                      help="LoRA adapter folder (models/<name>, from train_unsloth_lora.py); "
                           "default: the default adapter when it is on this machine")
    args.add_argument("--no-lora", action="store_true", help="the base model, without an adapter")
    args.add_argument("--backend", default=DEFAULT_BACKEND, choices=BACKENDS,
                      help="hf (default, what every measured score used), vllm, vllm_api or auto")
    args.add_argument("--vllm-url", type=str, default=None, help="URL of a running vLLM API server")
    args.add_argument("--workers", type=int, default=WORKERS,
                      help="questions in flight on a vLLM server (vllm_api only; other backends: one at a time)")
    args.add_argument("--micro-llm", action="store_true",
                      help="Enable micro-LLM query canonicalizer for P0 fallback on abstain")
    options = args.parse_args()
    model = None if options.policy == "p0_only" else load_model(
        options.model, lora_path=None if options.no_lora else options.lora_path, backend=options.backend, vllm_url=options.vllm_url)
    pipeline = build_pipeline(policy=options.policy, model=model, use_micro_canonicalizer=options.micro_llm)
    report, run_dir = run_split(pipeline, options.split, options.limit,
                                workers=options.workers, synthetic=options.synthetic)
    metrics = report["metrics"]
    print(json.dumps({k: v for k, v in report.items() if k != "metrics"}, ensure_ascii=False))
    print(f"PA {metrics['PA']} correct {metrics['Correct']} wrong {metrics['Incorrect']} abstain {metrics['Abstain']}")
    current().metric(split=options.split, policy=options.policy, run_dir=str(run_dir),
                     **{k: metrics[k] for k in ("PA", "Correct", "Incorrect", "Abstain")})
    print("RUN", run_dir)


if __name__ == "__main__":
    main()
