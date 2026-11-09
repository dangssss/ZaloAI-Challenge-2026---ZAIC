"""Labeled questions rewritten the way shop owners type, same meaning and same answer.

Validation and the synthetic set are almost fully answered, so they no longer show where
P0 misreads a question. This script rewrites each question of a split in one way at a time;
the answer does not change, so a variant that P0 gets wrong while it gets the original right
is a misread, found without the test sets:

    no_marks     Vietnamese marks dropped ("doanh thu thang 9/2025 bao nhieu")
    short_forms  chat short forms the train questions use (bnhiu, dthu, đc, vs, th, sp, ko)
    filler       chat words around the question ("cho mình hỏi", "... z?", "... ạ")
    typo         one slip in a common word: an extra "g" after a final n ("tiềng"), a tone
                 mark dropped ("bán" -> "ban"), a letter doubled
    month_style  months written another way (tháng 9/2025, 9/2025, thang 9/2025, th 9/25,
                 T9/2025, tháng 9 năm 2025)

Each kind is applied only where it changes the question; the original is kept as "orig", so
one run gives the baseline and the variants. Names, numbers and dates other than the month
are left as written. The random choices are seeded per question, so a set is reproducible.

    python training_code/data_generation/perturb_questions.py --split train          # .cache/datamate_lab/perturbed/train/
    python src/demo_lab/scripts/run_pipeline.py --split train --synthetic .cache/datamate_lab/perturbed/train --policy p0_only
    python training_code/data_generation/perturb_questions.py --flips demo_lab/runs/<run>/trace.jsonl

Held-out splits (validation, internal_test) are scored by kind only (the run writes no trace).
Output goes under .cache/ and is never committed.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Optional

ROOT = Path(__file__).resolve().parents[2]
for _path in (ROOT / "src", ROOT / "training_code"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from demo_lab.evaluation.runs import LabConfig, load_split, split_by_shop  # noqa: E402

OUT_DIR = ROOT / ".cache" / "datamate_lab" / "perturbed"
SEED = 20261107
MARK = "~"  # variant id = original id + MARK + kind

# Short forms counted in the train-split questions (bnhiu 107, bn 117, nhiu 131, dthu 268, đc 66,
# dc 67, vs 37, th 24, sp 5, ko 4); each pattern is replaced at word bounds, case kept apart.
SHORT_FORMS: list[tuple[str, tuple[str, ...]]] = [
    (r"bao nhiêu", ("bnhiu", "bn", "nhiu")),
    (r"doanh thu", ("dthu",)),
    (r"được", ("đc", "dc")),
    (r"với", ("vs",)),
    (r"sản phẩm", ("sp",)),
    (r"tháng(?= ?\d)", ("th",)),
    (r"không(?=\s*\??\s*$)", ("ko", "k")),
]
PREFIXES = ("cho mình hỏi, ", "mình hỏi xíu, ", "cho hỏi ")
SUFFIXES = (" z?", " vậy?", " ạ", " nha")
# Words owners type in most questions; a slip in one of them must not stop P0.
TYPO_WORDS = ("tiền", "bán", "doanh", "thu", "tháng", "nhiêu", "khách", "hàng", "đơn", "được",
              "nhiều", "nhất", "mua", "nợ", "trả", "bao")
TONES = {"̀", "́", "̃", "̉", "̣"}  # huyền, sắc, ngã, hỏi, nặng
MONTH = re.compile(r"(?<![\w/])(?:(?:tháng|thang|th|T)\s*)?(\d{1,2})\s*/\s*(\d{4})(?![\d/])"
                   r"|(?<!\w)(?:tháng|thang)\s+(\d{1,2})\s+(?:năm|nam)\s+(\d{4})(?!\d)", re.IGNORECASE)
QUARTER = re.compile(r"(?<!\w)(?:quý|quy|quys|q)\s*$", re.IGNORECASE)
MONTH_STYLES: tuple[Callable[[int, int], str], ...] = (
    lambda m, y: f"tháng {m}/{y}",
    lambda m, y: f"{m}/{y}",
    lambda m, y: f"thang {m}/{y}",
    lambda m, y: f"th {m}/{y % 100:02d}",
    lambda m, y: f"T{m}/{y}",
    lambda m, y: f"tháng {m} năm {y}",
)


def no_marks(text: str, rng: random.Random) -> str:
    """Every Vietnamese mark dropped, đ -> d; case kept."""
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return text.replace("đ", "d").replace("Đ", "D")


def short_forms(text: str, rng: random.Random) -> str:
    """Each phrase with a short form is shortened (one form picked per question)."""
    for pattern, forms in SHORT_FORMS:
        text = re.sub(rf"(?<!\w){pattern}(?!\w)", lambda _, f=rng.choice(forms): f, text, flags=re.IGNORECASE)
    return text


def filler(text: str, rng: random.Random) -> str:
    """Chat words before or after the question."""
    if rng.random() < 0.5:
        return rng.choice(PREFIXES) + text[:1].lower() + text[1:]
    return text.rstrip().rstrip("?").rstrip() + rng.choice(SUFFIXES)


def _slip(word: str, rng: random.Random) -> str:
    """One typing slip in a word; a word with no slip of a kind gets another kind."""
    slips = []
    if word.endswith("n"):
        slips.append(word + "g")
    decomposed = unicodedata.normalize("NFD", word)
    if any(c in TONES for c in decomposed):
        slips.append(unicodedata.normalize("NFC", "".join(c for c in decomposed if c not in TONES)))
    slips.append(word + word[-1])
    return rng.choice(slips)


def typo(text: str, rng: random.Random) -> str:
    """One slip in one of the common words the question holds."""
    spots = [m for m in re.finditer(r"\w+", text) if m.group(0).lower() in TYPO_WORDS]
    if not spots:
        return text
    spot = rng.choice(spots)
    return text[:spot.start()] + _slip(spot.group(0), rng) + text[spot.end():]


def month_style(text: str, rng: random.Random) -> str:
    """Every month written in another style than the question used."""
    def rewrite(found: re.Match) -> str:
        month, year = (int(found.group(1)), int(found.group(2))) if found.group(1) else \
            (int(found.group(3)), int(found.group(4)))
        if not 1 <= month <= 12 or QUARTER.search(found.string[:found.start()]):
            return found.group(0)  # "quý 4/2025" is a quarter, not a month
            return found.group(0)
        styles = [s(month, year) for s in MONTH_STYLES]
        others = [s for s in styles if s.lower() != found.group(0).lower()]
        return rng.choice(others)
    return MONTH.sub(rewrite, text)


KINDS: dict[str, Callable[[str, random.Random], str]] = {
    "no_marks": no_marks, "short_forms": short_forms, "filler": filler, "typo": typo, "month_style": month_style,
}


def variants(question: dict, kinds: list[str], seed: int = SEED) -> list[tuple[str, dict]]:
    """(kind, question) for the original and each kind that changes its wording."""
    out = [("orig", question)]
    for kind in kinds:
        rng = random.Random(f"{seed}:{question['id']}:{kind}")
        text = KINDS[kind](question["question"], rng)
        if text != question["question"]:
            out.append((kind, {**question, "id": f"{question['id']}{MARK}{kind}", "question": text}))
    return out


def write_set(split: str, kinds: list[str], out_dir: Path, seed: int = SEED) -> Counter:
    """questions.jsonl, answers.jsonl and families.jsonl (family = kind) of a split's variants."""
    config = LabConfig(root=ROOT, run_dir=OUT_DIR / "_split")
    split_by_shop(config)
    questions, truths = load_split(config, split)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts: Counter = Counter()
    with (out_dir / "questions.jsonl").open("w", encoding="utf-8") as q_file, \
            (out_dir / "answers.jsonl").open("w", encoding="utf-8") as a_file, \
            (out_dir / "families.jsonl").open("w", encoding="utf-8") as f_file:
        for question, truth in zip(questions, truths):
            for kind, variant in variants(question, kinds, seed):
                q_file.write(json.dumps(variant, ensure_ascii=False) + "\n")
                a_file.write(json.dumps({**truth, "id": variant["id"]}, ensure_ascii=False) + "\n")
                f_file.write(json.dumps({"id": variant["id"], "family": kind}, ensure_ascii=False) + "\n")
                counts[kind] += 1
    return counts


def flips(trace: Path) -> dict[str, list[dict]]:
    """Per kind, the variants scored worse than their original (original correct)."""
    rows = [json.loads(line) for line in trace.open(encoding="utf-8") if line.strip()]
    by_id = {row["id"]: row for row in rows}
    out: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if MARK not in row["id"]:
            continue
        origin, kind = row["id"].split(MARK, 1)
        base = by_id.get(origin)
        if base is not None and base["status"] == "correct" and row["status"] != "correct":
            out[kind].append({"id": origin, "status": row["status"], "original": base["question"],
                              "variant": row["question"], "branch": row.get("final_branch"),
                              "p0_reason": row.get("p0_reason"), "base_branch": base.get("final_branch")})
    return out


def _print_flips(trace: Path, show: int) -> None:
    rows = [json.loads(line) for line in trace.open(encoding="utf-8") if line.strip()]
    tried = Counter(row["id"].split(MARK, 1)[1] for row in rows if MARK in row["id"])
    found = flips(trace)
    for kind in sorted(tried):
        items = found.get(kind, [])
        status = Counter(item["status"] for item in items)
        print(f"{kind:12} {len(items):4} of {tried[kind]:4} variants lost a correct answer  {dict(status)}")
    reasons = Counter(str(item["p0_reason"])[:60] for items in found.values() for item in items)
    print("\nby P0 reason of the variant:")
    for reason, n in reasons.most_common(25):
        print(f"  {n:4}  {reason}")
    for kind, items in sorted(found.items()):
        print(f"\n== {kind}")
        for item in items[:show]:
            print(f"  [{item['status']}] {item['original']}\n      -> {item['variant']}\n      {item['branch']} | {str(item['p0_reason'])[:90]}")


def main(argv: Optional[list[str]] = None) -> None:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--split", default="train", choices=["train", "validation", "internal_test"])
    args.add_argument("--kinds", nargs="*", default=list(KINDS), choices=list(KINDS))
    args.add_argument("--seed", type=int, default=SEED)
    args.add_argument("--out", type=Path, default=None, help=f"default: {OUT_DIR}/<split>")
    args.add_argument("--flips", type=Path, default=None, help="a train run's trace.jsonl: list the lost answers")
    args.add_argument("--show", type=int, default=15, help="examples printed per kind with --flips")
    options = args.parse_args(argv)
    if options.flips:
        _print_flips(options.flips, options.show)
        return
    out = options.out or OUT_DIR / options.split
    counts = write_set(options.split, options.kinds, out, options.seed)
    print(json.dumps(dict(counts), ensure_ascii=False), "->", out)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
