r"""Data for the micro-LLM canonicalizer, a LoRA on Qwen3-4B served by vLLM as "canon" (models/canon-latest).

Target = a marked question of a train-split shop, in one of the styles owners write it
(month as a number or a word, "ngày" or "bữa", any date format). Input = that target with
1-3 kinds of noise stacked: marks dropped, short forms, filler, 1-2 slips, teencode (half A).
The target keeps every letter of the input once marks are folded (only marks restored, slips
mended, short forms and particles), which is what `faithful` accepts; 12% of rows are a clean
question left as it is.

Test (validation shops only): the same styles, plus a teencode family drawn from half B of
the lexicon, which no training row holds -> canon2/test (questions, answers, families).

    python training_code/data_generation/canon_data.py 2      # 2 variants per question -> .cache/datamate_lab/canon2/
    .cache/venv-train/Scripts/python.exe training_code/src/train_unsloth_lora.py \
        --dataset .cache/datamate_lab/canon2/data.jsonl --output models/canon-4b-<time> \
        --model-name Qwen/Qwen3-4B-Instruct-2507 --max-seq-len 256 --epochs 1 \
        --batch-size 8 --grad-accum 4 --lr 2e-4 --rank 16 --bits 16
"""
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

from data_generation import perturb_questions as pq  # noqa: E402

SEED = 20261109
SYSTEM = ("Bạn là bộ chuẩn hoá câu hỏi kinh doanh SME tiếng Việt. Hãy viết lại câu hỏi chat/sai chính tả thành "
          "một câu hỏi phân tích kinh doanh chuẩn, ngắn gọn, có dấu đầy đủ, giữ nguyên tên riêng và mốc thời gian. "
          "Chỉ trả về câu hỏi chuẩn duy nhất trên 1 dòng, không giải thích.")
MONTH_WORDS = {1: "một", 2: "hai", 3: "ba", 4: "tư", 5: "năm", 6: "sáu", 7: "bảy", 8: "tám", 9: "chín",
               10: "mười", 11: "mười một", 12: "mười hai"}
# teencode: half A trains, half B is only ever tested
TEEN_A = [(r"không", ["hem", "hok"]), (r"biết", ["bít"]), (r"muốn", ["mún"]), (r"thế", ["thía"]),
          (r"rồi", ["rùi"]), (r"chưa", ["chưa"]), (r"được", ["đc", "dc"]), (r"bao nhiêu", ["bn", "bnhiu"])]
TEEN_B = [(r"không", ["hông", "hong"]), (r"vậy", ["dị", "zị"]), (r"nhiều", ["nhìu"]), (r"tháng", ["thg"]),
          (r"mình", ["mk"]), (r"cửa hàng", ["ch"]), (r"gì", ["j"]), (r"bao nhiêu", ["nhiu"])]


def teencode(lexicon):
    def apply(text, rng):
        for word, forms in lexicon:
            if rng.random() < 0.8:
                text = re.sub(rf"(?<!\w){word}(?!\w)", lambda _: rng.choice(forms), text, flags=re.IGNORECASE)
        return text
    return apply


def typo2(text, rng):
    for _ in range(rng.randint(1, 2)):
        text = pq.typo(text, rng)
    return text


NOISE = {"no_marks": pq.no_marks, "short_forms": pq.short_forms, "filler": pq.filler, "typo": typo2,
         "teencode": teencode(TEEN_A)}


def month_word(text, rng):
    """"tháng 7" -> "tháng bảy", "tháng 7/2025" -> "tháng bảy năm 2025": the same month in words."""
    def word(m):
        n = int(m.group(1))
        if not 1 <= n <= 12:
            return m.group(0)
        return f"{m.group(0)[:5]} {MONTH_WORDS[n]}" + (f" năm {m.group(2)}" if m.group(2) else "")
    return re.sub(r"(?<!\w)[Tt]háng\s+(\d{1,2})(?:\s*/\s*(\d{4}))?(?![\d/])", word, text)


def days_as_meals(text, rng):
    return re.sub(r"(?<!\w)(bao nhiêu|mấy) ngày(?!\w)", r"\1 bữa", text)


STYLES = (("month_style", pq.month_style, 0.3), ("month_word", month_word, 0.35), ("bua", days_as_meals, 0.6))


def marked(text):
    return unicodedata.normalize("NFD", text) != "".join(
        c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn") or "đ" in text.lower()


def styled(text, rng):
    for name, fn, p in STYLES:
        if rng.random() < p:
            text = fn(text, rng) or text
    return text


def noisy(text, rng, low, high, kinds=NOISE):
    names = rng.sample(list(kinds), rng.randint(low, high))
    for name in names:
        text = kinds[name](text, rng) or text
    return text, names


def load(questions, answers, ids=None):
    gold = {json.loads(l)["id"]: json.loads(l) for l in open(answers, encoding="utf-8") if l.strip()}
    rows = [json.loads(l) for l in open(questions, encoding="utf-8") if l.strip()]
    return [(q, gold[q["id"]]) for q in rows if q["id"] in gold and (ids is None or q["id"] in ids)]


def split_ids(name):
    return set(json.load(open(ROOT / f".cache/datamate_lab/p0/labeled_split/{name}_ids.json"))["ids"])


def train_rows(variants, out):
    rng = random.Random(f"{SEED}-train")
    pairs = load(ROOT / "train/questions.jsonl", ROOT / "train/answers.jsonl", split_ids("train"))
    pairs += load(ROOT / ".cache/datamate_lab/synth/train/questions.jsonl", ROOT / ".cache/datamate_lab/synth/train/answers.jsonl")
    pairs = [(q, a) for q, a in pairs if marked(q["question"])]  # a bare question cannot show the marks
    rows, seen = [], set()
    for q, _ in pairs:
        for k in range(variants):
            target = styled(q["question"], rng)
            if rng.random() < 0.12:
                text, names = target, ["clean"]
            else:
                text, names = noisy(target, rng, 1, 3)
            if (text, target) in seen:
                continue
            seen.add((text, target))
            rows.append({"id": f"{q['id']}~{k}", "messages": [{"role": "system", "content": SYSTEM},
                                                              {"role": "user", "content": text}],
                         "reply": target, "kinds": names})
    random.Random(SEED).shuffle(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(len(rows), "train rows from", len(pairs), "marked questions ->", out)


def test_set(out_dir):
    rng = random.Random(f"{SEED}-test")
    pairs = load(ROOT / "train/questions.jsonl", ROOT / "train/answers.jsonl", split_ids("validation"))
    pairs += load(ROOT / ".cache/datamate_lab/synth/validation/questions.jsonl", ROOT / ".cache/datamate_lab/synth/validation/answers.jsonl")
    held = dict(NOISE, teencode=teencode(TEEN_B))
    out_dir.mkdir(parents=True, exist_ok=True)
    qs, ans, fam = [], [], []
    for q, a in pairs:
        for family in ("styled", "stacked", "teencode_b"):
            target = styled(q["question"], rng)
            if family == "styled":
                text, names = target, ["styled"]
            elif family == "stacked":
                text, names = noisy(target, rng, 2, 3, NOISE)
            else:
                text, names = noisy(target, rng, 1, 2, {k: v for k, v in held.items() if k != "teencode"})
                text = held["teencode"](text, rng); names.append("teencode_b")
            vid = f"{q['id']}~{family}"
            qs.append({**q, "id": vid, "question": text})
            ans.append({**a, "id": vid})
            fam.append({"id": vid, "family": family, "kinds": names, "target": target})
    for name, rows in (("questions", qs), ("answers", ans), ("families", fam)):
        (out_dir / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(len(qs), "test questions ->", out_dir)


if __name__ == "__main__":
    train_rows(int(sys.argv[1]) if len(sys.argv) > 1 else 2, ROOT / ".cache/datamate_lab/canon2/data.jsonl")
    test_set(ROOT / ".cache/datamate_lab/canon2/test")
