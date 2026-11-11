"""Micro-LLM Query Canonicalizer for rewriting noisy/colloquial SME queries.

Converts chat/slang/noisy queries into standard formal Vietnamese questions
so deterministic P0 solvers can execute them with 100% precision on DuckDB.
Only invoked when P0's fast pass yields 'abstain' (~2-5% of queries).

hieple241's design (88e89f6) with a trained adapter instead of three few-shots: a LoRA
on Qwen2.5-1.5B learned noisy -> clean rewrites of train-shop questions (stacked
perturbations of scripts/perturb_questions.py). A rewrite is used only when `faithful`:
the same numbers and dates, no content word added or dropped, only spellings mended.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from pathlib import Path
from typing import Any, Iterable, Optional

from datamate.evaluation.question_log import model_call

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "Bạn là bộ chuẩn hoá câu hỏi kinh doanh SME tiếng Việt. Hãy viết lại câu hỏi chat/sai chính tả thành "
    "một câu hỏi phân tích kinh doanh chuẩn, ngắn gọn, có dấu đầy đủ, giữ nguyên tên riêng và mốc thời gian. "
    "Chỉ trả về câu hỏi chuẩn duy nhất trên 1 dòng, không giải thích."
)

FEW_SHOTS = (
    ("th5 dthu mon tra vai m dc bnhiu z", "Doanh thu mặt hàng Trà vải (M) trong tháng 5 là bao nhiêu?"),
    ("ad xem giup doan thu thang vua qua the nao nhe ad", "Doanh thu tháng trước là bao nhiêu?"),
    ("mat hang nao hot nhat, ban chay nhat trong thang 5 vay shop", "Mặt hàng nào bán chạy nhất trong tháng 5?"),
)

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
# The trained rewrite adapter; without it the few-shot prompt above is used
ADAPTER = Path(os.environ.get("DATAMATE_CANON_ADAPTER",
                              Path(__file__).resolve().parents[3] / "models" / "canon-1.5b"))
_LOCK = threading.Lock()  # pipeline workers are threads: one model, one generate at a time
MAX_EDIT = 2  # a mended spelling is at most this many letters from the word typed


def _edits(a: str, b: str) -> int:
    """Levenshtein distance, stopped once it passes MAX_EDIT."""
    if abs(len(a) - len(b)) > MAX_EDIT:
        return MAX_EDIT + 1
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


# Folded particles a rewrite may add or drop: politeness, chat vocatives, "có ... là", "bao" of
# "bao nhiêu", and non-restrictive item / temporal connectors (trong, mặt hàng, món, sản phẩm).
PARTICLES = frozenset("""
    a ah ak nha nhe nhen nhi ha hen oi ne vay the day do roi
    cho hoi xiu minh em e anh chi ad shop tiem quan
    co la thi bao duoc giup xem biet voi trong mat mon sp san pham
""".split())
# Number words: "tháng ba" and "tháng bảy" are one letter apart and two months apart.
NUMBER_WORDS = frozenset("mot hai ba bon tu nam sau bay tam chin muoi lam mươi".split())


def mask_entities(question: str, entities: Iterable[str]) -> tuple[str, dict[str, str]]:
    """Replace matched shop entity mentions with immutable placeholders before canonicalization.

    Prevents small LLMs from corrupting, translating, or hallucinating specialized product
    or customer names (e.g. rewriting 'otrivin 0,1%' into 'Vinamilk').
    """
    if not entities or not question:
        return question, {}
    from datamate.question.normalizer import fold, fold_tokens

    candidates = []
    seen = set()
    for e in entities:
        e_str = str(e).strip()
        f = fold(e_str)
        if len(f) >= 3 and f not in seen:
            seen.add(f)
            tokens = fold_tokens(e_str)
            if len(tokens) >= 2 or (len(tokens) == 1 and len(tokens[0]) >= 4):
                candidates.append((e_str, f, tokens))
    candidates.sort(key=lambda x: (-len(x[2]), -len(x[1])))

    words = list(re.finditer(r"[a-zA-Z0-9]+", question))
    if not words:
        return question, {}
    word_tokens = [fold(m.group(0)) for m in words]

    masked = question
    mask_map: dict[str, str] = {}
    mask_idx = 0

    for canon_name, folded_name, ent_tokens in candidates:
        k = len(ent_tokens)
        if k < 1 or k > len(word_tokens):
            continue
        for i in range(len(word_tokens) - k + 1):
            if word_tokens[i:i + k] == ent_tokens:
                start_char = words[i].start()
                end_char = words[i + k - 1].end()
                placeholder = f"__ENTITY_{mask_idx}__"
                mask_map[placeholder] = canon_name
                masked = question[:start_char] + placeholder + question[end_char:]
                return masked, mask_map
    return masked, mask_map


def unmask_entities(text: str, mask_map: dict[str, str]) -> str:
    """Restore canonical entity names from placeholders."""
    for placeholder, canon_name in mask_map.items():
        text = text.replace(placeholder, canon_name)
    return text


def _words(text: str) -> list[str]:
    """Accent-folded words with chat short forms spelled out ("bnhiu" -> "bao nhieu", "dh" -> "don hang")."""
    from datamate.question.normalizer import TOKEN_MAP, fold  # ORIGINAL_MAP keys are marked: "rứa" and "rua" fold alike
    # Pre-normalize glued months like th7 -> tháng 7, thang5 -> tháng 5
    text = re.sub(r"(?<![\w/])(?:th|thang|tháng)(\d{1,2})(?=[/.-]\d|\b)", r"tháng \1", text, flags=re.I)
    out: list[str] = []
    words = re.findall(r"[^\W_]+|%", text.lower())
    for i, word in enumerate(words):
        spelled = TOKEN_MAP.get(fold(word))
        if word == "th" and i + 1 < len(words) and words[i + 1][:1].isdigit():
            spelled = "tháng"  # "th 5/26" is "tháng 5/26"
        out += fold(spelled).split() if spelled else [fold(word)]
    return out


def _same_word(a: str, b: str) -> bool:
    """One word, its spelling mended: a slip of a letter or two, never a number or a number word."""
    if a == b or re.sub(r"(.)\1+", r"\1", a) == re.sub(r"(.)\1+", r"\1", b):
        return True  # "nợợ" -> "nợ", "thángg" -> "tháng"
    if any(ch.isdigit() for ch in a + b) or a in NUMBER_WORDS or b in NUMBER_WORDS or min(len(a), len(b)) <= 2:
        return False
    return _edits(a, b) <= (1 if max(len(a), len(b)) <= 4 else MAX_EDIT)


def faithful(question: str, rewritten: str, protected: Iterable[str] = ()) -> bool:
    """The rewrite asks the same question: the same letters once marks are folded away.

    Restoring marks keeps every letter ("Thang bay" -> "Tháng bảy"), so the two sides are
    compared accent-folded, word by word in order: a word may be mended by a letter or two
    ("thuu" -> "thu", "đơng" -> "đơn"), a short form spelled out ("bnhiu" -> "bao nhiêu"),
    a particle added or dropped. Anything else -- a word dropped ("tháng trước" -> "trước"),
    a word invented ("hem kê đơn" -> "hải sản"), a number or a number word changed -- asks
    another question. A word of the shop's own names (`protected`: folded words of its products,
    customers, units...) may get its marks back but no letter changed: "Chocopie" -> "Chocoie"
    or "bn nồi" -> "bao nhiêu nhỉ" loses the name the question asks about.
    """
    from difflib import SequenceMatcher
    asked, said, keep = _words(question), _words(rewritten), frozenset(protected)
    linear = True
    for op, i1, i2, j1, j2 in SequenceMatcher(None, asked, said, autojunk=False).get_opcodes():
        if op != "equal" and not _paired(asked[i1:i2], said[j1:j2], keep):
            linear = False
            break
    if linear:
        return True

    # Slot-agnostic fallback when small LLMs permute sentence clauses (e.g. moving time adverbial)
    critical_polarity = frozenset({"khong", "ko", "tang", "giam", "chua"})
    diff = set(asked) ^ set(said)
    if diff & critical_polarity:
        return False
    try:
        from datamate.router.template_router import same_slots
        if same_slots(question, rewritten):
            if not keep or not (diff & keep):
                return True
    except Exception:
        pass
    return False


def _paired(left: list[str], right: list[str], keep: frozenset[str] = frozenset()) -> bool:
    """Words of a differing stretch pair off in order, mended; a particle left unpaired may go
    ("baoo nhiêuu z" -> "bao nhiêu": "baoo" pairs with "bao", though "bao" alone is a particle)."""
    i = j = 0
    while i < len(left) and j < len(right):
        if _same_word(left[i], right[j]) and (left[i] == right[j] or left[i] not in keep):
            i, j = i + 1, j + 1
        elif left[i] in PARTICLES:
            i += 1
        elif right[j] in PARTICLES:
            j += 1
        else:
            return False
    return all(w in PARTICLES for w in left[i:] + right[j:])


_MARKED: Optional[frozenset[str]] = None


def marked_words() -> frozenset[str]:
    """Folded words shop questions write with marks (scripts/build_marked_words.py)."""
    global _MARKED
    if _MARKED is None:
        from datamate.paths import RESOURCES
        path = RESOURCES / "marked_words.json"
        _MARKED = frozenset(json.loads(path.read_text(encoding="utf-8"))) if path.is_file() else frozenset()
    return _MARKED


def doubtful(question: str, normalized: Any, protected: Iterable[str] = ()) -> bool:
    """The question is worth a rewrite: a word left unread, a slip mended, or marks lost.

    `normalized` is the question's NormalizedQuestion. Marks lost: a word that shop questions
    write with marks ("tháng", "huỷ") typed bare, not a name of the shop's data. Such a question
    may hold a phrase the word rules read only when marked ("tháng bảy", "bao nhiêu bữa").
    """
    from datamate.question.normalizer import fold
    if normalized.unknown or any(rule in ("typo", "telex", "glued") for *_, rule in normalized.changes):
        return True
    keep, marked = set(protected), marked_words()
    return any(word.isascii() and fold(word) in marked and fold(word) not in keep
               for word in re.findall(r"[^\W\d_]+", question.lower()))


class MicroCanonicalizer:
    """Lazy-loaded micro-LLM (Qwen2.5-1.5B, with the rewrite adapter when present)."""

    def __init__(self, model_id: str = MODEL_ID, device: Optional[str] = None, adapter: Optional[Path] = ADAPTER):
        self.model_id = model_id
        self._device_str = device or os.environ.get("DATAMATE_CANON_DEVICE")
        self.adapter = Path(adapter) if adapter and Path(adapter).exists() else None
        self._tokenizer = None
        self._model = None
        self._device = None
        self._available = None

    def _load(self) -> bool:
        with _LOCK:
            return self._load_once()

    def _load_once(self) -> bool:
        if self._available is not None:
            return self._available
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            if self._device_str:
                self._device = self._device_str
            else:
                self._device = "cuda" if torch.cuda.is_available() else "cpu"

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_id, local_files_only=True)
            dtype = torch.float16 if self._device == "cuda" else torch.float32
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                dtype=dtype,
                local_files_only=True,  # never downloads: no cached model, no canonicalizer
            ).to(self._device)
            if self.adapter is not None:
                from peft import PeftModel
                self._model = PeftModel.from_pretrained(self._model, str(self.adapter))
            self._model.eval()
            self._available = True
            logger.info("MicroCanonicalizer loaded %s (adapter %s) on %s", self.model_id, self.adapter, self._device)
            return True
        except Exception as error:
            logger.warning("MicroCanonicalizer unavailable: %s", error)
            self._available = False
            return False

    def canonicalize(self, question: str, max_new_tokens: int = 64, entities: Optional[Iterable[str]] = None) -> str:
        """Rewrite noisy/colloquial text into canonical question text."""
        if not question or len(question.strip()) < 4:
            return question
        masked_q, mask_map = mask_entities(question, entities) if entities else (question, {})
        url = os.environ.get("DATAMATE_CANON_URL")
        if url:
            ahead = _REWRITES.get(masked_q)  # prefetch() asked it already, beside many others
            if ahead is None:
                res = self._served(url, masked_q, max_new_tokens)
                return unmask_entities(res, mask_map) if mask_map else res
            model_call("canon", _RAW.get(masked_q))  # the question's log shows the reply it used
            return unmask_entities(ahead, mask_map) if mask_map else ahead
        if not self._load():
            return question

        import torch

        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        if self.adapter is None:  # the adapter was trained without examples in its prompt
            for u, a in FEW_SHOTS:
                messages.append({"role": "user", "content": u})
                messages.append({"role": "assistant", "content": a})
        messages.append({"role": "user", "content": masked_q})

        try:
            prompt = self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self._tokenizer(prompt, return_tensors="pt").to(self._device)
            with _LOCK, torch.no_grad():
                outputs = self._model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self._tokenizer.eos_token_id,
                )
            generated = outputs[0][inputs["input_ids"].shape[1]:]
            raw = self._tokenizer.decode(generated, skip_special_tokens=True)
            model_call("canon", raw)
            res = _first_line(raw, masked_q)
            return unmask_entities(res, mask_map) if mask_map else res
        except Exception as error:
            logger.warning("Canonicalization failed: %s", error)
            return question

    @staticmethod
    def _served(url: str, question: str, max_new_tokens: int) -> str:
        """The rewrite adapter served by vLLM beside the parser's (vllm_wsl.sh: "canon" on Qwen3-4B)."""
        try:
            return MicroCanonicalizer._request(url, question, max_new_tokens)
        except Exception as error:  # noqa: BLE001  no server: the question stands as asked
            logger.warning("Canonicalization failed: %s", error)
            return question

    @staticmethod
    def _request(url: str, question: str, max_new_tokens: int) -> str:
        import urllib.request
        body = json.dumps({"model": os.environ.get("DATAMATE_CANON_MODEL", "canon"),
                           "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                                        {"role": "user", "content": question}],
                           "temperature": 0, "max_tokens": max_new_tokens}).encode("utf-8")
        request = urllib.request.Request(f"{url.rstrip('/')}/chat/completions", data=body,
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=60) as response:
            raw = json.loads(response.read())["choices"][0]["message"]["content"]
        _RAW[question] = raw
        model_call("canon", raw)  # inside a question's recording only (prefetch has none)
        return _first_line(raw, question)


_REWRITES: dict[str, str] = {}
_RAW: dict[str, str] = {}  # the model's reply as written, for the question logs


def prefetched(questions: Iterable[str]) -> list[str]:
    """The questions among these whose rewrite prefetch() holds."""
    return [question for question in questions if question in _REWRITES]


def prefetch(questions: Iterable[str], workers: Optional[int] = None) -> int:
    """Rewrite the doubtful questions up front, many at once, with the served adapter.

    P0 answers one question at a time (pipeline.answer_all), so a rewrite asked from inside it
    holds every other worker up, and vLLM gets one request where it could batch a dozen.
    Doubtful is judged here without the shop's names, which only ever makes fewer questions
    doubtful: a question P0 still wants rewritten later (it abstained) is asked then. A failed
    request is not kept, so the question is asked again when P0 reaches it. Returns how many
    questions were rewritten.
    """
    url = os.environ.get("DATAMATE_CANON_URL")
    if not url:
        return 0
    from concurrent.futures import ThreadPoolExecutor
    from datamate.question.normalizer import normalize_question

    todo = []
    for question in dict.fromkeys(questions):
        if not question or len(question.strip()) < 4 or question in _REWRITES:
            continue
        try:
            if doubtful(question, normalize_question(question)):
                todo.append(question)
        except Exception:  # noqa: BLE001  judged again inside P0
            continue

    def ask(question: str) -> Optional[str]:
        try:
            return MicroCanonicalizer._request(url, question, 64)
        except Exception as error:  # noqa: BLE001
            logger.warning("Canonicalization prefetch failed: %s", error)
            return None

    workers = workers or int(os.environ.get("DATAMATE_CANON_WORKERS", "16"))
    with ThreadPoolExecutor(max(1, workers)) as pool:
        for question, rewritten in zip(todo, pool.map(ask, todo)):
            if rewritten is not None:
                _REWRITES[question] = rewritten
    return sum(question in _REWRITES for question in todo)


def _first_line(raw_text: str, question: str) -> str:
    """The one rewritten question in a model reply, or the question when the reply holds none."""
    lines = [line.strip() for line in (raw_text or "").splitlines() if line.strip()]
    if not lines:
        return question
    clean = lines[0].strip("\"'“”`* ")
    if clean.startswith("Câu hỏi chuẩn:"):
        clean = clean[len("Câu hỏi chuẩn:"):].strip()
    return clean if len(clean) >= 5 else question


_GLOBAL_CANONICALIZER: Optional[MicroCanonicalizer] = None


def get_canonicalizer(model_id: str = MODEL_ID) -> MicroCanonicalizer:
    """Singleton getter for the MicroCanonicalizer."""
    global _GLOBAL_CANONICALIZER
    if _GLOBAL_CANONICALIZER is None:
        _GLOBAL_CANONICALIZER = MicroCanonicalizer(model_id=model_id)
    return _GLOBAL_CANONICALIZER
