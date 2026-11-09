"""Answer every question of one question-set folder and write the submission file.

The folder is any DataMate set laid out like the organiser's: questions.jsonl,
rulebook.md, calendar.csv and data/<shop>/. The set's own rulebook and calendar
are used, so a private set with new shops and new industry rules runs the same way.

    python src/datamate/cli/submit.py --set-dir public_test --out result/submission.jsonl
    PYTHONPATH=src python -m datamate.cli.validate_submission --submission result/submission.jsonl --questions public_test/questions.jsonl

The default LLM is Qwen3-4B-Instruct-2507 with the LoRA adapter in
models/ merged in (pipeline.DEFAULT_LORA); the checkpoints are not in git,
so on a machine without it the base model is used (--no-lora asks for that directly).

The default policy is router: on train (one shop held out at a time) it scores 0.9425
against 0.9010 for p0_first, which submits every P0 answer whatever its solver's record.

Each line of the output: {"id", "type", "answer"} (or "reason" for unanswerable).
A trace line per question goes to <out>.log.jsonl. The run itself (console, one event per
question with its step times, CPU / RAM / GPU samples, summary) goes to the run log,
logs/<time>_submit/ (runlog.py).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from datamate.llm.local_model import BACKENDS, DEFAULT_BACKEND, DEFAULT_MODEL, MODELS  # noqa: E402
from datamate.pipeline import (DEFAULT_LORA, POLICIES, WORKERS, build_pipeline, load_model,  # noqa: E402
                               read_questions, write_submission)
from datamate.runlog import current, logged_run  # noqa: E402


@logged_run("submit")
def main() -> None:
    args = argparse.ArgumentParser(description="Generate submission for evaluation/test set")
    args.add_argument("--set-dir", required=True, type=Path)
    args.add_argument("--out", required=True, type=Path)
    args.add_argument("--policy", default="router", choices=POLICIES)
    args.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(MODELS))
    args.add_argument("--lora-path", type=Path, default=DEFAULT_LORA,
                      help="LoRA adapter folder (models/<name>, from train_unsloth_lora.py); "
                           "default: the default adapter when it is on this machine")
    args.add_argument("--no-lora", action="store_true", help="the base model, without an adapter")
    args.add_argument("--backend", default=DEFAULT_BACKEND, choices=BACKENDS,
                      help="hf (default, what every measured score used), vllm, vllm_api or auto")
    args.add_argument("--vllm-url", type=str, default=None, help="URL of a running vLLM API server")
    args.add_argument("--limit", type=int, default=None)
    args.add_argument("--progress-every", type=int, default=25)
    args.add_argument("--workers", type=int, default=WORKERS,
                      help="questions in flight on a vLLM server (vllm_api only; other backends: one at a time)")
    args.add_argument("--log-dir", type=Path, default=None,
                      help="per-question records (questions.jsonl: id, answer, elapsed_ms, thinking, code) and the "
                           "pipeline trace (trace.jsonl) go here, e.g. /result/logs; default: <out>.log.jsonl only")
    args.add_argument("--micro-llm", action="store_true",
                      help="Enable micro-LLM query canonicalizer for P0 fallback on abstain")
    options = args.parse_args()
    for name in ("questions.jsonl", "rulebook.md", "calendar.csv", "data"):
        if not (options.set_dir / name).exists():
            raise SystemExit(f"{options.set_dir} has no {name}")
    questions = read_questions(options.set_dir / "questions.jsonl")[:options.limit]
    run = current()
    with run.stage("model_load"):
        model = None if options.policy == "p0_only" else load_model(
            options.model, lora_path=None if options.no_lora else options.lora_path, backend=options.backend,
            vllm_url=options.vllm_url)
    with run.stage("pipeline_build"):
        pipeline = build_pipeline(options.set_dir, options.policy, model,
                                  use_micro_canonicalizer=options.micro_llm)
    run.metric(set_dir=str(options.set_dir), policy=options.policy, questions=len(questions))
    with run.stage("answer"):
        write_submission(pipeline, questions, options.out, progress_every=options.progress_every,
                         workers=options.workers, log_dir=options.log_dir)
    print("WROTE", options.out, "and", options.log_dir or options.out.with_suffix(".log.jsonl"))


if __name__ == "__main__":
    main()
