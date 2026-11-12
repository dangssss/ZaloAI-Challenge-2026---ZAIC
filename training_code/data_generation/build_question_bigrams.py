"""Build src/datamate/resources/question_bigrams.json: word pairs of well-typed questions.

The context speller (question/context_speller.py) picks, for a word it cannot read, the
candidate that fits its neighbours: "trkng bình" is "trung bình", "táhng 9" is "tháng 9".
This file holds what it needs, counted on accent-folded tokens (numbers as "<n>"):

    unigrams  word -> count
    bigrams   "w1 w2" -> count (pairs seen at least twice; "<s>" and "</s>" mark the ends)
    marked    folded word -> its most frequent spelling with marks ("thang" -> "tháng")

Sources: questions of the train-split shops (validation and internal_test shops are left
out, so scores on them stay honest), the synthetic train questions, and the rulebook.

    python training_code/data_generation/build_question_bigrams.py
"""
from __future__ import annotations

import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _path in (ROOT / "src", ROOT / "training_code"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from datamate.evaluation.runs import LabConfig, load_split, split_by_shop  # noqa: E402
from datamate.paths import RESOURCES  # noqa: E402
from datamate.question.context_speller import NUM, sentence_tokens  # noqa: E402
from datamate.question.normalizer import fold  # noqa: E402

OUT = RESOURCES / "question_bigrams.json"
MARKED_WORD = re.compile(r"[^\W\d_]+")


def texts() -> list[str]:
    config = LabConfig(root=ROOT, run_dir=ROOT / ".cache" / "datamate_lab" / "bigrams" / "_split")
    split_by_shop(config)
    questions, _ = load_split(config, "train")
    out = [row["question"] for row in questions]
    synth = ROOT / ".cache" / "datamate_lab" / "synth" / "train" / "questions.jsonl"
    if synth.exists():
        out += [json.loads(line)["question"] for line in synth.open(encoding="utf-8") if line.strip()]
    rulebook = (ROOT / "train" / "rulebook.md").read_text(encoding="utf-8")
    out += [line for line in re.split(r"[\n.;:]", rulebook) if len(line.split()) >= 3]
    return out


def build(lines: list[str]) -> dict:
    unigrams: Counter = Counter()
    bigrams: Counter = Counter()
    spellings: dict[str, Counter] = defaultdict(Counter)
    toned: Counter = Counter()
    for line in lines:
        tokens = sentence_tokens(line)
        unigrams.update(tokens)
        padded = ["<s>", *tokens, "</s>"]
        bigrams.update(f"{a} {b}" for a, b in zip(padded, padded[1:]))
        words = [unicodedata.normalize("NFC", w.lower()) for w in MARKED_WORD.findall(line)]
        if sum(fold(w) != w for w in words) * 2 < len(words):
            continue  # typed mostly without marks: a bare word here says nothing about its marks
        for word in words:
            spellings[fold(word)][word] += 1
        raw = [unicodedata.normalize("NFC", w.lower()) for w in re.findall(r"[^\W_]+", line)]
        folded = [NUM if any(c.isdigit() for c in w) else fold(w) for w in raw]
        for i, word in enumerate(raw):
            if fold(word) != word:  # a word with marks next to its neighbours: "tháng <n>", "coi giùm"
                if i + 1 < len(raw):
                    toned[f"{word} {folded[i + 1]}"] += 1
                if i:
                    toned[f"{folded[i - 1]} {word}"] += 1
    retone = retone_forms(spellings)
    targets = set(retone.values())
    return {"unigrams": dict(sorted(unigrams.items())),
            "bigrams": {k: v for k, v in sorted(bigrams.items()) if v >= 2},
            "marked": marked_forms(spellings),
            "retone": retone,
            "toned_pairs": sorted(k for k, v in toned.items() if v >= 2 and set(k.split()) & targets),
            "spelled": sorted(w for counts in spellings.values() for w, n in counts.items() if n >= 2)}


def retone_forms(spellings: dict[str, Counter], share: float = 0.5, least: int = 3) -> dict[str, str]:
    """Folded word -> the spelling with marks to use for marks never seen on it ("quỷ" -> "quý").

    The most frequent spelling with marks, when it is at least half of all spellings."""
    out = {}
    for folded, counts in sorted(spellings.items()):
        marked = [(n, w) for w, n in counts.items() if w != folded]
        if not marked:
            continue
        n, word = max(marked)
        if n >= least and n >= share * sum(counts.values()):
            out[folded] = word
    return out


def marked_forms(spellings: dict[str, Counter], share: float = 0.9, least: int = 3) -> dict[str, str]:
    """Folded word -> its spelling, when well-typed questions spell it one way with marks.

    "thang" -> "tháng"; "trung" (trung bình) and "qua" (hôm qua / quá) are left out, so a
    mended word is written bare rather than with the wrong marks.
    """
    out = {}
    for folded, counts in sorted(spellings.items()):
        word, n = counts.most_common(1)[0]
        if word != folded and n >= least and n >= share * sum(counts.values()):
            out[folded] = word
    return out


def main() -> None:
    data = build(texts())
    OUT.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"{len(data['unigrams'])} words, {len(data['bigrams'])} pairs, {len(data['marked'])} marked -> {OUT}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
