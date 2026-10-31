"""A local instruct model on the GPU, used by the query parser (one model at a time).

    model = LocalModel(**MODELS["Qwen3-4B"]); model.load()
    text, input_tokens, output_tokens, seconds = model.generate(messages)
"""

from __future__ import annotations

import gc
import time
from typing import Any, Optional

import torch

MODELS: dict[str, dict[str, Any]] = {
    "Qwen3-4B": {"model_id": "Qwen/Qwen3-4B-Instruct-2507", "family": "qwen"},
    "Qwen3-4B-4bit": {"model_id": "Qwen/Qwen3-4B-Instruct-2507", "family": "qwen", "load_in_4bit": True},
    "Qwen2.5-1.5B": {"model_id": "Qwen/Qwen2.5-1.5B-Instruct", "family": "qwen"},
    "Qwen2.5-7B": {"model_id": "Qwen/Qwen2.5-7B-Instruct", "family": "qwen"},
    "Qwen2.5-7B-4bit": {"model_id": "Qwen/Qwen2.5-7B-Instruct", "family": "qwen", "load_in_4bit": True},
    "Qwen2.5-14B": {"model_id": "Qwen/Qwen2.5-14B-Instruct", "family": "qwen"},
    "Qwen2.5-14B-4bit": {"model_id": "Qwen/Qwen2.5-14B-Instruct", "family": "qwen", "load_in_4bit": True},
    "Phi-4-mini": {"model_id": "microsoft/Phi-4-mini-instruct", "family": "phi"},
    "Gemma-4-E2B": {"model_id": "google/gemma-4-E2B-it", "family": "gemma4"},
}
DEFAULT_MODEL = "Qwen3-4B"
MAX_NEW_TOKENS = 160  # Reduced from 384: QuerySpec JSON is ~40-70 tokens, saving 60-70% generation time
MAX_PROMPT_TOKENS = 6144


class JsonClosureStoppingCriteria:
    """Stops generation immediately when the top-level JSON object '{...}' is fully closed."""

    def __init__(self, tokenizer: Any, prompt_len: int):
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len

    def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
        gen_ids = input_ids[0][self.prompt_len:]
        if len(gen_ids) < 6:
            return False
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        first_brace = text.find("{")
        if first_brace == -1:
            return False
        open_cnt = 0
        in_string = False
        escape = False
        for ch in text[first_brace:]:
            if escape:
                escape = False
                continue
            if ch == "\\":
                escape = True
                continue
            if ch == '"':
                in_string = not in_string
                continue
            if not in_string:
                if ch == '{':
                    open_cnt += 1
                elif ch == '}':
                    open_cnt -= 1
                    if open_cnt == 0:
                        return True
        return False


class LocalModel:
    """A causal LM loaded on CUDA; greedy decoding with early JSON stopping and 4-bit quantization support."""

    def __init__(self, model_id: str, family: str, load_in_4bit: bool = False, load_in_8bit: bool = False,
                 max_new_tokens: int = MAX_NEW_TOKENS, assistant_model_id: Optional[str] = None,
                 lora_path: Optional[str] = None):
        self.model_id = model_id
        self.family = family
        self.load_in_4bit = load_in_4bit
        self.load_in_8bit = load_in_8bit
        self.max_new_tokens = max_new_tokens
        self.assistant_model_id = assistant_model_id
        self.lora_path = lora_path
        self.model: Any = None
        self.tokenizer: Any = None
        self.assistant_model: Any = None

    def load(self) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=False)
        model_class = AutoModelForCausalLM
        if self.family == "gemma4":
            from transformers import Gemma4ForCausalLM
            model_class = Gemma4ForCausalLM

        model_kwargs: dict[str, Any] = {
            "device_map": "auto",
            "low_cpu_mem_usage": True,
            "trust_remote_code": False,
        }

        if self.load_in_4bit:
            try:
                from transformers import BitsAndBytesConfig
                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
                    bnb_4bit_use_double_quant=True,
                )
            except Exception:
                model_kwargs["load_in_4bit"] = True
        elif self.load_in_8bit:
            model_kwargs["load_in_8bit"] = True
        else:
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            model_kwargs["dtype"] = dtype
            model_kwargs["attn_implementation"] = "sdpa"

        self.model = model_class.from_pretrained(self.model_id, **model_kwargs)
        if self.lora_path:
            # A failed adapter load must stop the run: falling back to the base model
            # silently would score the base model under the adapter's name.
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, self.lora_path)
            if not (self.load_in_4bit or self.load_in_8bit):
                self.model = self.model.merge_and_unload()  # same speed as the base model
        self.model.eval()

        if self.assistant_model_id:
            try:
                self.assistant_model = AutoModelForCausalLM.from_pretrained(
                    self.assistant_model_id,
                    dtype=torch.float16,
                    device_map="auto",
                    low_cpu_mem_usage=True,
                )
                self.assistant_model.eval()
            except Exception:
                self.assistant_model = None

    def unload(self) -> None:
        """Free the GPU memory, so another model can be loaded."""
        self.model = self.tokenizer = self.assistant_model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def generate(self, messages: list[dict[str, str]], stop_on_json: bool = True) -> tuple[str, int, int, float]:
        """One greedy completion: (text, input tokens, output tokens, seconds)."""
        from transformers import StoppingCriteriaList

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

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": False,
            "use_cache": True,
        }
        if stop_on_json:
            gen_kwargs["stopping_criteria"] = StoppingCriteriaList([
                JsonClosureStoppingCriteria(self.tokenizer, input_tokens)
            ])
        if self.assistant_model is not None:
            gen_kwargs["assistant_model"] = self.assistant_model

        started = time.perf_counter()
        with torch.inference_mode():
            output = self.model.generate(**inputs, **gen_kwargs)
        output_ids = output[0][input_tokens:]
        text = self.tokenizer.decode(output_ids, skip_special_tokens=True)
        return text, input_tokens, int(output_ids.numel()), time.perf_counter() - started

    def sample(self, messages: list[dict[str, str]], n: int, temperature: float = 0.8,
               max_new_tokens: int = 256) -> list[str]:
        """n sampled completions of one prompt, for rejection sampling (never used to answer)."""
        if self.model is None:
            raise RuntimeError(f"Model is not loaded: {self.model_id}")
        inputs = self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                    return_tensors="pt", return_dict=True)
        inputs = {name: value.to(self.model.device) for name, value in inputs.items()}
        input_tokens = int(inputs["input_ids"].shape[-1])
        with torch.inference_mode():
            output = self.model.generate(**inputs, do_sample=True, temperature=temperature, top_p=0.95,
                                         num_return_sequences=n, max_new_tokens=max_new_tokens, use_cache=True)
        return [self.tokenizer.decode(row[input_tokens:], skip_special_tokens=True) for row in output]
