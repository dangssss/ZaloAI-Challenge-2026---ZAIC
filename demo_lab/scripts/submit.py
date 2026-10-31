"""Answer every question of one question-set folder and write the submission file.

The folder is any DataMate set laid out like the organiser's: questions.jsonl,
rulebook.md, calendar.csv and data/<shop>/. The set's own rulebook and calendar
are used, so a private set with new shops and new industry rules runs the same way.

    python demo_lab/scripts/submit.py --set-dir public_test --out result/submission.jsonl --policy p0_first
    python demo_lab/scripts/submit.py --set-dir public_test --out result/submission.jsonl --policy p0_first --backend vllm
    python demo_lab/scripts/submit.py --set-dir public_test --out result/submission.jsonl --policy p0_first --backend vllm_api --vllm-url http://localhost:8000/v1

Each line of the output: {"id", "type", "answer"} (or "reason" for unanswerable).
A trace line per question goes to <out>.log.jsonl.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demo_lab.llm.local_model import DEFAULT_MODEL, MODELS  # noqa: E402
from demo_lab.pipeline import POLICIES, build_pipeline, load_model, read_questions, write_submission  # noqa: E402


def main() -> None:
    args = argparse.ArgumentParser(description="Generate submission for evaluation/test set")
    args.add_argument("--set-dir", required=True, type=Path)
    args.add_argument("--out", required=True, type=Path)
    args.add_argument("--policy", default="p0_first", choices=POLICIES)
    args.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(MODELS))
    args.add_argument("--lora-path", type=str, default=None, help="Path to fine-tuned LoRA weights adapter")
    args.add_argument("--backend", default="auto", choices=["auto", "vllm", "vllm_api", "hf"],
                      help="Inference engine: vLLM (in-process or API) or HuggingFace")
    args.add_argument("--vllm-url", type=str, default=None, help="URL of external vLLM API server")
    args.add_argument("--limit", type=int, default=None)
    args.add_argument("--progress-every", type=int, default=25)
    options = args.parse_args()
    for name in ("questions.jsonl", "rulebook.md", "calendar.csv", "data"):
        if not (options.set_dir / name).exists():
            raise SystemExit(f"{options.set_dir} has no {name}")
    questions = read_questions(options.set_dir / "questions.jsonl")[:options.limit]
    model = None if options.policy == "p0_only" else load_model(
        options.model, lora_path=options.lora_path, backend=options.backend, vllm_url=options.vllm_url
    )
    write_submission(build_pipeline(options.set_dir, options.policy, model), questions, options.out, progress_every=options.progress_every)
    print("WROTE", options.out, "and", options.out.with_suffix(".log.jsonl"))


if __name__ == "__main__":
    main()
