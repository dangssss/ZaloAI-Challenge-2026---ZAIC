"""Noisy questions made without the noise functions the canonicalizer was trained on.

The heavy-noise set (canon_data.py) and the canon adapter share perturb_questions.py, so a
score on it shows how well the adapter undoes its own noise. This script writes questions an
independent way, so the score says how the system meets noise nobody listed:

    keys      typing slips made per keystroke: a neighbouring key, a letter dropped, added or
              swapped with the next, Telex keys left in when the input method is off
              ("được" -> "dduwowcj"), another tone mark ("bán" -> "bản"), two words run
              together; then sometimes every mark dropped or the whole question lowercased
    names     one rare word (a product, customer or staff name) typed wrong (--families names)
    llm_chat  the base model (no adapter) rewrites the question the way an owner texts it;
              a rewrite that changes a number or a name is retried, then dropped

Only common words are slipped: a word asked in questions of three or more train shops. Names
and numbers stay as written, so the labeled answer still holds. Choices are seeded per
question, so a set is reproducible (llm_chat as far as the server is deterministic).

    python training_code/data_generation/wild_noise.py --split validation --llm-url http://localhost:8000/v1
    python training_code/data_generation/wild_noise.py --split train --sample 500 --llm-url ...

The validation set (validation shops, plus the synthetic validation questions) is scored by
family only; the train sample is for reading the misreads. Output: .cache/datamate_lab/wild/.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import unicodedata
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Optional

ROOT = Path(__file__).resolve().parents[2]
for _path in (ROOT / "src", ROOT / "training_code"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from datamate.evaluation.runs import LabConfig, load_split, split_by_shop  # noqa: E402

OUT_DIR = ROOT / ".cache" / "datamate_lab" / "wild"
SEED = 20261112
MARK = "~"
MODEL = "Qwen/Qwen3-4B-Instruct-2507"

# A QWERTY keyboard: the keys next to each letter.
ROWS = ("qwertyuiop", "asdfghjkl", "zxcvbnm")
NEIGHBOURS: dict[str, str] = {}
for _r, _row in enumerate(ROWS):
    for _c, _key in enumerate(_row):
        near = [_row[i] for i in (_c - 1, _c + 1) if 0 <= i < len(_row)]
        for _other in (_r - 1, _r + 1):
            if 0 <= _other < len(ROWS):
                near += [ROWS[_other][i] for i in (_c - 1, _c, _c + 1) if 0 <= i < len(ROWS[_other])]
        NEIGHBOURS[_key] = "".join(near)

# Combining marks -> Telex keys.
TONE_KEYS = {"́": "s", "̀": "f", "̉": "r", "̃": "x", "̣": "j"}
SHAPE_KEYS = {"̂": None, "̆": "w", "̛": "w"}  # circumflex doubles the vowel
TONES = tuple(TONE_KEYS)
WORD = re.compile(r"[^\W\d_]+")


def fold(text: str) -> str:
    text = unicodedata.normalize("NFD", text.lower())
    return "".join(c for c in text if unicodedata.category(c) != "Mn").replace("đ", "d")


def telex(word: str) -> str:
    """The keys typed for a word in Telex, as left in the text when the input method is off."""
    out, tone = [], ""
    for char in unicodedata.normalize("NFD", word):
        if char in TONE_KEYS:
            tone = TONE_KEYS[char]
        elif char in SHAPE_KEYS:
            key = SHAPE_KEYS[char]
            out.append(out[-1] if key is None and out else key or "")
        elif char in "đĐ":
            out.append(char.replace("đ", "dd").replace("Đ", "Dd"))
        else:
            out.append(char)
    return "".join(out) + tone


def other_tone(word: str, rng: random.Random) -> str:
    """The word with its tone mark replaced by another one."""
    parts = unicodedata.normalize("NFD", word)
    tones = [c for c in parts if c in TONES]
    if not tones:
        return word
    new = rng.choice([t for t in TONES if t != tones[0]])
    return unicodedata.normalize("NFC", parts.replace(tones[0], new, 1))


def _letters(word: str) -> list[int]:
    return [i for i, c in enumerate(word) if c.isalpha()]


def neighbour(word: str, rng: random.Random) -> str:
    spots = [i for i in _letters(word) if word[i].lower() in NEIGHBOURS]
    if not spots:
        return word
    i = rng.choice(spots)
    return word[:i] + rng.choice(NEIGHBOURS[word[i].lower()]) + word[i + 1:]


def drop(word: str, rng: random.Random) -> str:
    if len(word) < 3:
        return word
    i = rng.randrange(len(word))
    return word[:i] + word[i + 1:]


def extra(word: str, rng: random.Random) -> str:
    spots = [i for i in _letters(word) if word[i].lower() in NEIGHBOURS]
    if not spots:
        return word
    i = rng.choice(spots)
    return word[:i + 1] + rng.choice(NEIGHBOURS[word[i].lower()]) + word[i + 1:]


def swap(word: str, rng: random.Random) -> str:
    if len(word) < 3:
        return word
    i = rng.randrange(len(word) - 1)
    return word[:i] + word[i + 1] + word[i] + word[i + 2:]


SLIPS: dict[str, Callable[[str, random.Random], str]] = {
    "neighbour": neighbour, "drop": drop, "extra": extra, "swap": swap,
    "telex": lambda w, rng: telex(w), "tone": other_tone,
}


def common_words(questions: list[dict], min_shops: int = 3) -> frozenset[str]:
    """Words (as written, lowercased) asked in questions of at least `min_shops` shops."""
    shops: dict[str, set] = defaultdict(set)
    for row in questions:
        for word in WORD.findall(row["question"].lower()):
            shops[word].add(row.get("business_id"))
    return frozenset(w for w, s in shops.items() if len(s) >= min_shops)


def keys(text: str, rng: random.Random, common: frozenset[str]) -> tuple[str, list[str]]:
    """2-4 keystroke slips in common words, then maybe marks dropped or lowercased."""
    done: list[str] = []
    for _ in range(rng.randint(2, 4)):
        spots = [m for m in WORD.finditer(text) if m.group(0).lower() in common and len(m.group(0)) > 1
                 and not text[m.end():m.end() + 1].isdigit() and not text[max(m.start() - 1, 0):m.start()].isdigit()]
        if not spots:
            break
        spot = rng.choice(spots)
        if rng.random() < 0.12:  # two words run together
            after = text[spot.end():]
            if after.startswith(" ") and after[1:2].isalpha():
                text = text[:spot.end()] + after[1:]
                done.append("join")
                continue
        name = rng.choice(list(SLIPS))
        slipped = SLIPS[name](spot.group(0), rng)
        if slipped != spot.group(0):
            text = text[:spot.start()] + slipped + text[spot.end():]
            done.append(name)
    if rng.random() < 0.3:
        text = unicodedata.normalize("NFC", "".join(
            c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")).replace("đ", "d").replace("Đ", "D")
        done.append("no_marks")
    elif rng.random() < 0.3:
        text = text.lower()
        done.append("lower")
    return text, done


# ---- llm_chat ---------------------------------------------------------------------------

CHAT_PROMPT = (
    "Bạn là chủ một cửa hàng nhỏ ở Việt Nam, đang nhắn tin nhanh trên điện thoại để hỏi trợ lý về số liệu "
    "của tiệm. Hãy viết lại câu hỏi dưới đây đúng kiểu bạn hay gõ: có thể viết tắt, gõ không dấu hoặc thiếu dấu, "
    "gõ sai vài chữ, thêm từ đệm, đổi trật tự câu. Bắt buộc giữ nguyên ý hỏi, mọi con số, ngày tháng, mã và tên "
    "riêng (tên hàng, tên khách, tên nhân viên). Chỉ trả về đúng một câu đã viết lại, không giải thích."
)
NUMBER = re.compile(r"\d+")
NAME = re.compile(r"\([^)]*\)|\"[^\"]*\"|“[^”]*”")


def numbers(text: str) -> list[str]:
    """Digit groups, a year as its last two digits so 2025 and 25 count as the same."""
    return sorted(str(int(n[-2:])) if len(n) == 4 and n.startswith("20") else str(int(n)) for n in NUMBER.findall(text))


def names(text: str) -> list[str]:
    """Words a rewrite must keep: capitalised words after the first, and quoted or bracketed parts."""
    words = text.split()
    found = [w for w in words[1:] if w[:1].isupper() and WORD.search(w)]
    found += NAME.findall(text)
    return [fold(re.sub(r"[^\w\s]", " ", w)).strip() for w in found if fold(w).strip()]


def keeps_meaning(original: str, rewrite: str) -> bool:
    """Same numbers, every name still there (marks and case ignored), and not the original."""
    if not rewrite or fold(rewrite) == fold(original) or len(rewrite) > 2 * len(original) + 40:
        return False
    if numbers(original) != numbers(rewrite):
        return False
    folded = " ".join(fold(re.sub(r"[^\w\s]", " ", rewrite)).split())
    return all(name in folded for name in names(original))


def chat(url: str, question: str, seed: int, timeout: int = 60) -> str:
    body = {"model": MODEL, "temperature": 0.9, "top_p": 0.95, "seed": seed, "max_tokens": 120,
            "messages": [{"role": "system", "content": CHAT_PROMPT}, {"role": "user", "content": question}]}
    request = urllib.request.Request(url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        text = json.loads(response.read())["choices"][0]["message"]["content"]
    lines = [line.strip().strip('"“”') for line in text.splitlines() if line.strip()]
    return lines[0] if lines else ""


def llm_chat(url: str, question: dict, tries: int = 3) -> Optional[str]:
    for attempt in range(tries):
        seed = random.Random(f"{SEED}:{question['id']}:{attempt}").randrange(2 ** 31)
        try:
            rewrite = chat(url, question["question"], seed)
        except Exception:
            return None
        if keeps_meaning(question["question"], rewrite):
            return rewrite
    return None


# ---- sets -------------------------------------------------------------------------------

def sources(split: str, sample: Optional[int]) -> tuple[list[dict], list[dict], list[dict]]:
    """(questions, answers, every train-split question for the common words) of a split."""
    config = LabConfig(root=ROOT, run_dir=OUT_DIR / "_split")
    split_by_shop(config)
    train_questions, _ = load_split(config, "train")
    questions, answers = load_split(config, split)
    if split == "validation":
        synth = ROOT / ".cache" / "datamate_lab" / "synth" / "validation"
        read = lambda f: [json.loads(l) for l in (synth / f).open(encoding="utf-8") if l.strip()]
        if synth.exists():
            questions, answers = questions + read("questions.jsonl"), answers + read("answers.jsonl")
    if sample and sample < len(questions):
        pairs = list(zip(questions, answers))
        random.Random(SEED).shuffle(pairs)
        questions, answers = [list(x) for x in zip(*pairs[:sample])]
    return questions, answers, train_questions


def name_slip(text: str, rng: random.Random, common: frozenset[str]) -> tuple[str, list[str]]:
    """A slip in a name: one rare word (a product, customer or staff name) typed wrong.

    One keystroke slip, two in a word of seven letters or more half of the time; the rest of
    the question is left as written. The `keys` family never touches such words."""
    spots = [m for m in WORD.finditer(text) if len(m.group(0)) >= 4 and m.group(0).lower() not in common
             and not text[m.end():m.end() + 1].isdigit() and not text[max(m.start() - 1, 0):m.start()].isdigit()]
    if not spots:
        return text, []
    spot = rng.choice(spots)
    word, done = spot.group(0), []
    for _ in range(2 if len(word) >= 7 and rng.random() < 0.5 else 1):
        name = rng.choice(("neighbour", "drop", "extra", "swap"))
        slipped = SLIPS[name](word, rng)
        if slipped != word:
            word, done = slipped, done + [name]
    return text[:spot.start()] + word + text[spot.end():], done


def write_set(split: str, out_dir: Path, url: Optional[str], sample: Optional[int], workers: int = 8,
              families: tuple[str, ...] = ("keys", "llm_chat")) -> Counter:
    questions, answers, train_questions = sources(split, sample)
    common = common_words(train_questions)
    chats: list[Optional[str]] = [None] * len(questions)
    if url and "llm_chat" in families:
        with ThreadPoolExecutor(workers) as pool:
            chats = list(pool.map(lambda q: llm_chat(url, q), questions))
    out_dir.mkdir(parents=True, exist_ok=True)
    counts: Counter = Counter()
    rows: dict[str, list] = {"questions": [], "answers": [], "families": []}
    for question, answer, rewrite in zip(questions, answers, chats):
        variants = []
        if "keys" in families:
            rng = random.Random(f"{SEED}:{question['id']}:keys")
            variants.append(("keys", *keys(question["question"], rng, common)))
        if "names" in families:
            rng = random.Random(f"{SEED}:{question['id']}:names")
            variants.append(("names", *name_slip(question["question"], rng, common)))
        if "llm_chat" not in families:
            pass
        elif rewrite:
            variants.append(("llm_chat", rewrite, ["llm"]))
        else:
            counts["llm_chat_dropped" if url else "llm_chat_skipped"] += 1
        for family, text, kinds in variants:
            if text == question["question"]:
                continue
            vid = f"{question['id']}{MARK}{family}"
            rows["questions"].append({**question, "id": vid, "question": text})
            rows["answers"].append({**answer, "id": vid})
            rows["families"].append({"id": vid, "family": family, "kinds": kinds, "source": question["question"]})
            counts[family] += 1
    for name, items in rows.items():
        (out_dir / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items),
                                               encoding="utf-8")
    return counts


def main(argv: Optional[list[str]] = None) -> None:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--split", default="validation", choices=["train", "validation", "internal_test"])
    args.add_argument("--sample", type=int, default=None, help="this many source questions, seeded")
    args.add_argument("--llm-url", default=None, help="a vLLM server serving the base model; without it, keys only")
    args.add_argument("--out", type=Path, default=None, help=f"default: {OUT_DIR}/<split>")
    args.add_argument("--families", nargs="+", default=["keys", "llm_chat"], choices=["keys", "llm_chat", "names"])
    args.add_argument("--seed", type=int, default=SEED, help="another seed gives other slips of the same questions")
    options = args.parse_args(argv)
    globals()["SEED"] = options.seed
    counts = write_set(options.split, options.out or OUT_DIR / options.split, options.llm_url, options.sample,
                       families=tuple(options.families))
    print(json.dumps(dict(counts), ensure_ascii=False), "->", options.out or OUT_DIR / options.split)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
