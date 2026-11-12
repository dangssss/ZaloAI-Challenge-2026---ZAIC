"""Training data for a canon adapter that also mends keystroke slips (experiment B).

canon_data.py taught the rewrite adapter the noise of perturb_questions.py: marks dropped,
short forms, filler, a doubled letter, teencode. Owners also slip on the keyboard: a
neighbouring key, a letter dropped, added or swapped with the next, another tone mark. This
script keeps every row of the current training set (.cache/datamate_lab/canon2/data.jsonl)
and adds up to three keystroke variants per marked train-split question:

    1-3 words of three letters or more get one slip each (a rewrite may mend a word by one
    letter, two for a long word: llm/canonicalizer.py `faithful`), then sometimes every mark
    is dropped or the question is lowercased. Numbers are never touched.

Train-split shops only (validation and internal_test shops stay unseen). The slips are the
same kind as the `keys` family of wild_noise.py, so that family's score is optimistic for an
adapter trained on this; judge it by the other families and sets.

    python training_code/data_generation/canon_keys_data.py      # -> .cache/datamate_lab/canon3/data.jsonl
"""
from __future__ import annotations

import json
import random
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _path in (ROOT / "src", ROOT / "training_code"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from data_generation import canon_data as cd  # noqa: E402
from data_generation import perturb_questions as pq  # noqa: E402
from datamate.llm.canonicalizer import faithful  # noqa: E402

SEED = 20261113
VARIANTS = 3  # keystroke variants per question (about a quarter of the rows)
BASE = ROOT / ".cache" / "datamate_lab" / "canon2" / "data.jsonl"
OUT = ROOT / ".cache" / "datamate_lab" / "canon3" / "data.jsonl"
KEYBOARD = ("qwertyuiop", "asdfghjkl", "zxcvbnm")
TONES = ("́", "̀", "̉", "̃", "̣")
WORD = re.compile(r"[^\W\d_]+")


def _near(key: str) -> str:
    for r, row in enumerate(KEYBOARD):
        c = row.find(key)
        if c < 0:
            continue
        out = [row[i] for i in (c - 1, c + 1) if 0 <= i < len(row)]
        for other in (r - 1, r + 1):
            if 0 <= other < len(KEYBOARD):
                out += [KEYBOARD[other][i] for i in (c - 1, c, c + 1) if 0 <= i < len(KEYBOARD[other])]
        return "".join(out)
    return ""


def slip(word: str, rng: random.Random) -> str:
    """One keystroke slip in a word."""
    kind = rng.choice(("near", "drop", "extra", "swap", "tone"))
    letters = [i for i, c in enumerate(word) if _near(c.lower())]
    if kind == "tone":
        parts = unicodedata.normalize("NFD", word)
        tones = [c for c in parts if c in TONES]
        if tones:
            return unicodedata.normalize("NFC", parts.replace(tones[0], rng.choice([t for t in TONES if t != tones[0]]), 1))
        kind = "near"
    if kind == "drop" and len(word) >= 4:
        i = rng.randrange(len(word))
        return word[:i] + word[i + 1:]
    if kind == "swap" and len(word) >= 4:
        i = rng.randrange(len(word) - 1)
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    if not letters:
        return word
    i = rng.choice(letters)
    key = rng.choice(_near(word[i].lower()))
    return word[:i + 1] + key + word[i + 1:] if kind == "extra" else word[:i] + key + word[i + 1:]


def keystrokes(text: str, rng: random.Random) -> tuple[str, list[str]]:
    spots = [m for m in WORD.finditer(text) if len(m.group(0)) >= 3
             and not text[m.end():m.end() + 1].isdigit() and not text[max(m.start() - 1, 0):m.start()].isdigit()]
    if not spots:
        return text, []
    chosen = sorted(rng.sample(spots, min(len(spots), rng.randint(1, 3))), key=lambda m: m.start(), reverse=True)
    for m in chosen:  # right to left, so earlier offsets stay valid
        text = text[:m.start()] + slip(m.group(0), rng) + text[m.end():]
    kinds = [f"keys{len(chosen)}"]
    roll = rng.random()
    if roll < 0.3:
        text = pq.no_marks(text, rng)
        kinds.append("no_marks")
    elif roll < 0.5:
        text = text.lower()
        kinds.append("lower")
    return text, kinds


def main() -> None:
    rng = random.Random(f"{SEED}-keys")
    base = [json.loads(line) for line in BASE.open(encoding="utf-8") if line.strip()]
    pairs = cd.load(ROOT / "train/questions.jsonl", ROOT / "train/answers.jsonl", cd.split_ids("train"))
    pairs += cd.load(ROOT / ".cache/datamate_lab/synth/train/questions.jsonl",
                     ROOT / ".cache/datamate_lab/synth/train/answers.jsonl")
    pairs = [(q, a) for q, a in pairs if cd.marked(q["question"])]
    added = []
    for q, _ in pairs:
        target, seen = q["question"], set()
        for k in range(VARIANTS):
            text, kinds = keystrokes(target, rng)
            if text == target or text in seen or not faithful(text, target):
                continue  # a rewrite the guard would refuse at inference teaches nothing usable
            seen.add(text)
            added.append({"id": f"{q['id']}~keys{k}", "messages": [{"role": "system", "content": cd.SYSTEM},
                                                                   {"role": "user", "content": text}],
                          "reply": target, "kinds": kinds})
    rows = base + added
    random.Random(SEED).shuffle(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    summary = {"base_rows": len(base), "keystroke_rows": len(added), "rows": len(rows), "base": str(BASE.relative_to(ROOT))}
    (OUT.parent / "data_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary), "->", OUT)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
