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

import logging
import os
import re
import threading
from pathlib import Path
from typing import Optional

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
                              Path(__file__).resolve().parents[1] / "checkpoints" / "canon-1.5b"))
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


def faithful(question: str, rewritten: str) -> bool:
    """The rewrite asks the same: same numbers and dates, every content word matched both ways.

    Both sides are normalized first (short forms, marks); a word may differ only by a mended
    spelling ("tiềng" -> "tiền", "nhiu" -> "nhiêu"), so no product, filter or period is added
    or dropped by the model.
    """
    from demo_lab.router.template_router import FILLER, _slots
    q_numbers, q_words = _slots(question)
    r_numbers, r_words = _slots(rewritten)
    if q_numbers != r_numbers:
        return False
    asked, said = q_words - FILLER, r_words - FILLER

    def near(word: str, pool: set[str]) -> bool:
        return word in pool or any(_edits(word, other) <= MAX_EDIT for other in pool)

    return all(near(w, r_words) for w in asked) and all(near(w, q_words) for w in said)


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

    def canonicalize(self, question: str, max_new_tokens: int = 64) -> str:
        """Rewrite noisy/colloquial text into canonical question text."""
        if not question or len(question.strip()) < 4:
            return question
        if not self._load():
            return question

        import torch

        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        if self.adapter is None:  # the adapter was trained without examples in its prompt
            for u, a in FEW_SHOTS:
                messages.append({"role": "user", "content": u})
                messages.append({"role": "assistant", "content": a})
        messages.append({"role": "user", "content": question})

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
            raw_text = self._tokenizer.decode(generated, skip_special_tokens=True).strip()

            # Clean output to single canonical question
            lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
            if not lines:
                return question
            clean = lines[0].strip("\"'“”`* ")
            if clean.startswith("Câu hỏi chuẩn:"):
                clean = clean[len("Câu hỏi chuẩn:"):].strip()
            return clean if len(clean) >= 5 else question
        except Exception as error:
            logger.warning("Canonicalization failed: %s", error)
            return question


_GLOBAL_CANONICALIZER: Optional[MicroCanonicalizer] = None


def get_canonicalizer(model_id: str = MODEL_ID) -> MicroCanonicalizer:
    """Singleton getter for the MicroCanonicalizer."""
    global _GLOBAL_CANONICALIZER
    if _GLOBAL_CANONICALIZER is None:
        _GLOBAL_CANONICALIZER = MicroCanonicalizer(model_id=model_id)
    return _GLOBAL_CANONICALIZER
