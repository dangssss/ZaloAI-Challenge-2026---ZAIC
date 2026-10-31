"""Run the whole pipeline on a split of train/ and score it (see evaluation/runner.py).

    python demo_lab/scripts/run_pipeline.py --split train --limit 300 --policy llm_first
    python demo_lab/scripts/run_pipeline.py --split validation --policy router     # aggregates only
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demo_lab.evaluation.runner import run_split  # noqa: E402
from demo_lab.evaluation.runs import SPLITS  # noqa: E402
from demo_lab.llm.local_model import DEFAULT_MODEL, MODELS  # noqa: E402
from demo_lab.pipeline import POLICIES, build_pipeline, load_model  # noqa: E402


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--split", default="train", choices=["train", *SPLITS])
    args.add_argument("--limit", type=int, default=None)
    args.add_argument("--policy", default="router", choices=POLICIES)
    args.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(MODELS))
    args.add_argument("--lora", type=Path, default=None, help="LoRA adapter folder (scripts/finetune.py)")
    options = args.parse_args()
    model = None if options.policy == "p0_only" else load_model(options.model, options.lora)
    report, run_dir = run_split(build_pipeline(policy=options.policy, model=model), options.split, options.limit)
    metrics = report["metrics"]
    print(json.dumps({k: v for k, v in report.items() if k != "metrics"}, ensure_ascii=False))
    print(f"PA {metrics['PA']} correct {metrics['Correct']} wrong {metrics['Incorrect']} abstain {metrics['Abstain']}")
    print("RUN", run_dir)


if __name__ == "__main__":
    main()
