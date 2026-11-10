"""Question texts of the train split for the template router (router/template_router.py).

Writes src/datamate/resources/template_questions.json: the train questions as written, one
string each, in file order. The image has no train/ folder, so the router reads this file.

    python training_code/data_generation/build_templates.py [--questions train/questions.jsonl]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from datamate.paths import RESOURCES, TRAIN_DIR  # noqa: E402


def build(questions: Path) -> list[str]:
    rows = [json.loads(line) for line in questions.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [row["question"] for row in rows if row.get("question")]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--questions", type=Path, default=TRAIN_DIR / "questions.jsonl")
    parser.add_argument("--out", type=Path, default=RESOURCES / "template_questions.json")
    opts = parser.parse_args()
    texts = build(opts.questions)
    opts.out.write_text(json.dumps(texts, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"{len(texts)} templates -> {opts.out}")


if __name__ == "__main__":
    main()
