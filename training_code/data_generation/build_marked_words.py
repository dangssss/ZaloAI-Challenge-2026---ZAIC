"""Words shop questions write with marks: one typed without them is a question to mend.

Counts, over the questions of train-split shops typed with marks, how often each accent-folded word is
written with Vietnamese marks. A word written with marks nearly always ("tháng", "bảy", "huỷ")
seen bare ("thang", "bay", "huy") tells the micro-LLM canonicalizer the question lost its marks;
words that are bare by nature ("doanh", "thu", "ca") never qualify.

    python training_code/data_generation/build_marked_words.py
"""

from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from demo_lab.paths import RESOURCES, TRAIN_DIR  # noqa: E402
from demo_lab.question.normalizer import fold  # noqa: E402

OUT = RESOURCES / "marked_words.json"
SPLIT = TRAIN_DIR.parent / ".cache" / "datamate_lab" / "p0" / "labeled_split" / "train_ids.json"
MIN_SEEN = 5        # a word seen fewer times says nothing
MIN_MARKED = 0.9    # share of its sightings written with marks


def main() -> None:
    ids = set(json.loads(SPLIT.read_text(encoding="utf-8"))["ids"])
    seen, marked = collections.Counter(), collections.Counter()
    for line in (TRAIN_DIR / "questions.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["id"] not in ids:
            continue
        words = re.findall(r"[^\W\d_]+", row["question"].lower())
        if all(fold(word) == word for word in words):
            continue  # typed without marks throughout: says nothing of which words carry them
        for word in words:
            folded = fold(word)
            if len(folded) < 2 or not folded.isascii():
                continue
            seen[folded] += 1
            marked[folded] += word != folded
    words = sorted(w for w, n in seen.items() if n >= MIN_SEEN and marked[w] / n >= MIN_MARKED)
    OUT.write_text(json.dumps(words, ensure_ascii=False, indent=0) + "\n", encoding="utf-8")
    print(f"{len(words)} words written with marks (of {len(seen)} seen, {len(ids)} questions) -> {OUT}")


if __name__ == "__main__":
    main()
