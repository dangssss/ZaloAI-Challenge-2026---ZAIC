"""Build src/datamate/resources/question_vocab.json: accent-folded words of well-typed text.

Sources: the rulebook, every train question, and every word typed with
Vietnamese marks in train questions (question text only, never answers). A word must count at least three; telex leftovers ("hangf") of a
more frequent word are dropped.
The file only lists words and counts; the question normalizer uses it to
recognise a typo as a typo. Run from the repository root:

    python training_code/data_generation/build_question_vocab.py
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _path in (ROOT / "src", ROOT / "training_code"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from datamate.question.normalizer import TOKEN_MAP, _split_glued, fold, fold_tokens, telex_decode  # noqa: E402
from datamate.runlog import logged_run  # noqa: E402


@logged_run("build_question_vocab")
def main() -> None:
    counts: Counter[str] = Counter()
    for line in (ROOT / "train/questions.jsonl").read_text(encoding="utf-8").splitlines():
        counts.update(fold_tokens(json.loads(line)["question"]))
    # A word typed with Vietnamese marks is a real word; question text only, no answers.
    for path in (ROOT / "train" / "questions.jsonl",):
        for line in path.read_text(encoding="utf-8").splitlines():
            for word in re.findall(r"[^\W\d_]+", json.loads(line)["question"]):
                if fold(word) != word.lower():
                    counts.update({fold(word): 3})
    rulebook = set(fold_tokens((ROOT / "train/rulebook.md").read_text(encoding="utf-8")))
    for token in rulebook:
        counts[token] += 3  # rulebook words are well typed
    vocab = {}
    for token, n in counts.items():
        if n < 3 or token.isdigit() or len(token) > 20 or any(ch.isdigit() for ch in token):
            continue
        decoded = telex_decode(token)
        if decoded != token and counts.get(decoded, 0) > n:
            continue  # a telex leftover of a more common word
        if token in TOKEN_MAP:
            continue  # abbreviations are rewritten, not kept as words
        vocab[token] = n
    # Rare glued words ("nhiềuđơn" typed with marks) are two words, not one.
    for token in [t for t, n in vocab.items() if n < 10 and _split_glued(t, vocab)]:
        del vocab[token]
    out = ROOT / "src/datamate/resources/question_vocab.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(sorted(vocab.items())), ensure_ascii=False, indent=0) + "\n", encoding="utf-8")
    print(f"wrote {len(vocab)} words to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
