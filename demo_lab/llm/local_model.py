"""A local instruct model on the GPU, used by the query parser (one model at a time).

    model = LocalModel(**MODELS["Qwen3-4B"]); model.load()
    text, input_tokens, output_tokens, seconds = model.generate(messages)
"""

from __future__ import annotations

import time
from typing import Any

MODELS: dict[str, dict[str, str]] = {
    "Qwen3-4B": {"model_id": "Qwen/Qwen3-4B-Instruct-2507", "family": "qwen"},
    "Qwen2.5-1.5B": {"model_id": "Qwen/Qwen2.5-1.5B-Instruct", "family": "qwen"},
    "Qwen2.5-7B": {"model_id": "Qwen/Qwen2.5-7B-Instruct", "family": "qwen"},
    "Qwen2.5-14B": {"model_id": "Qwen/Qwen2.5-14B-Instruct", "family": "qwen"},
    "Phi-4-mini": {"model_id": "microsoft/Phi-4-mini-instruct", "family": "phi"},
    "Gemma-4-E2B": {"model_id": "google/gemma-4-E2B-it", "family": "gemma4"},
}
DEFAULT_MODEL = "Qwen3-4B"
MAX_NEW_TOKENS = 384
MAX_PROMPT_TOKENS = 6144


class LocalModel:
    """A causal LM loaded on CUDA; greedy decoding, so a run is repeatable."""

    def __init__(self, model_id: str, family: str):
        self.model_id, self.family = model_id, family
        self.model: Any = None
        self.tokenizer: Any = None

    def load(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=False)
        model_class = AutoModelForCausalLM
        if self.family == "gemma4":
            from transformers import Gemma4ForCausalLM
            model_class = Gemma4ForCausalLM
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.model = model_class.from_pretrained(self.model_id, dtype=dtype, device_map="auto",
                                                 attn_implementation="sdpa", low_cpu_mem_usage=True,
                                                 trust_remote_code=False)
        self.model.eval()

    def unload(self) -> None:
        """Free the GPU memory, so another model can be loaded."""
        import gc

        import torch

        self.model = self.tokenizer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def generate(self, messages: list[dict[str, str]]) -> tuple[str, int, int, float]:
        """One greedy completion: (text, input tokens, output tokens, seconds)."""
        import torch

        if self.model is None:
            raise RuntimeError(f"Model is not loaded: {self.model_id}")
        options: dict[str, Any] = {"tokenize": True, "add_generation_prompt": True,
                                   "return_tensors": "pt", "return_dict": True}
        if self.family == "gemma4":
            options["enable_thinking"] = False
        inputs = self.tokenizer.apply_chat_template(messages, **options)
        inputs = {name: value.to(self.model.device) for name, value in inputs.items()}
        input_tokens = int(inputs["input_ids"].shape[-1])
        if input_tokens > MAX_PROMPT_TOKENS:
            raise ValueError(f"Prompt too long ({input_tokens} tokens)")
        started = time.perf_counter()
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, use_cache=True)
        output_ids = output[0][input_tokens:]
        text = self.tokenizer.decode(output_ids, skip_special_tokens=True)
        return text, input_tokens, int(output_ids.numel()), time.perf_counter() - started
