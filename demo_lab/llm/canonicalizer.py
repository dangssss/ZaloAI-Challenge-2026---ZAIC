"""Micro-LLM Query Canonicalizer for rewriting noisy/colloquial SME queries.

Converts chat/slang/noisy queries into standard formal Vietnamese questions
so deterministic P0 solvers can execute them with 100% precision on DuckDB.
Only invoked when P0's fast pass yields 'abstain' (~2-5% of queries).
"""

from __future__ import annotations

import logging
import re
import time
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


class MicroCanonicalizer:
    """Lazy-loaded micro-LLM (Qwen2.5-0.5B or 1.5B) for query canonicalization."""

    def __init__(self, model_id: str = "Qwen/Qwen2.5-0.5B-Instruct", device: Optional[str] = None):
        self.model_id = model_id
        self._device_str = device
        self._tokenizer = None
        self._model = None
        self._device = None
        self._available = None

    def _load(self) -> bool:
        if self._available is not None:
            return self._available
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            if self._device_str:
                self._device = self._device_str
            else:
                self._device = "cuda" if torch.cuda.is_available() else "cpu"

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            dtype = torch.float16 if self._device == "cuda" else torch.float32
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                torch_dtype=dtype,
            ).to(self._device)
            self._model.eval()
            self._available = True
            logger.info("MicroCanonicalizer loaded %s on %s", self.model_id, self._device)
            return True
        except Exception as error:
            logger.warning("MicroCanonicalizer unavailable: %s", error)
            self._available = False
            return False

    def canonicalize(self, question: str, max_new_tokens: int = 35) -> str:
        """Rewrite noisy/colloquial text into canonical question text."""
        if not question or len(question.strip()) < 4:
            return question
        if not self._load():
            return question

        import torch

        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for u, a in FEW_SHOTS:
            messages.append({"role": "user", "content": u})
            messages.append({"role": "assistant", "content": a})
        messages.append({"role": "user", "content": question})

        try:
            prompt = self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self._tokenizer(prompt, return_tensors="pt").to(self._device)
            with torch.no_grad():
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


def get_canonicalizer(model_id: str = "Qwen/Qwen2.5-0.5B-Instruct") -> MicroCanonicalizer:
    """Singleton getter for the MicroCanonicalizer."""
    global _GLOBAL_CANONICALIZER
    if _GLOBAL_CANONICALIZER is None:
        _GLOBAL_CANONICALIZER = MicroCanonicalizer(model_id=model_id)
    return _GLOBAL_CANONICALIZER
