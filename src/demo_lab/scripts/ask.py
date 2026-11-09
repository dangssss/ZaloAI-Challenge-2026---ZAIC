"""Ask the pipeline one question and see every stage of its answer.

    python src/demo_lab/scripts/ask.py --shop biz_124 --as-of 2026-05-25 "Tháng 3/2026 doanh thu bao nhiêu?"
    python src/demo_lab/scripts/ask.py --shop biz_124 --as-of 2026-05-25 --p0-only "..."   # no GPU needed
    python src/demo_lab/scripts/ask.py --set-dir <folder> --shop <id> --as-of <date> "..."  # any question-set folder

The set folder holds rulebook.md, calendar.csv and data/<shop>/ (train/ by default).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from demo_lab.llm.local_model import DEFAULT_MODEL, MODELS  # noqa: E402
from demo_lab.paths import TRAIN_DIR  # noqa: E402
from demo_lab.pipeline import build_pipeline, load_model, stages  # noqa: E402
from demo_lab.runlog import logged_run  # noqa: E402


@logged_run("ask")
def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Vietnamese text on a Windows console
    args = argparse.ArgumentParser()
    args.add_argument("question")
    args.add_argument("--shop", required=True, help="business_id, e.g. biz_124")
    args.add_argument("--as-of", required=True, help="the question's as_of_date, YYYY-MM-DD")
    args.add_argument("--set-dir", type=Path, default=TRAIN_DIR)
    args.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(MODELS))
    args.add_argument("--p0-only", action="store_true", help="skip the LLM branch")
    options = args.parse_args()
    policy = "p0_only" if options.p0_only else "router"
    pipeline = build_pipeline(options.set_dir, policy, None if options.p0_only else load_model(options.model))
    question = {"id": "ask", "business_id": options.shop, "question": options.question, "as_of_date": options.as_of}
    final, trace = pipeline.answer(question)
    for stage, value in stages(final, trace).items():
        print(f"{stage:<20} {json.dumps(value, ensure_ascii=False, default=str)}")


if __name__ == "__main__":
    main()
