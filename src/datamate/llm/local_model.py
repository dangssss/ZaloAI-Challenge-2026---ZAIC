"""A local or served instruct model on the GPU, used by the query parser.

Backends (`backend=`):
1. hf (default): HuggingFace AutoModelForCausalLM, bf16 or 4-bit / 8-bit. Every measured
   score so far comes from this backend.
2. vllm: in-process vLLM (Linux / WSL only; pip install vllm).
3. vllm_api: a running vLLM / SGLang server (e.g. http://localhost:8000/v1).
4. auto: vllm_api if a server answers, else vllm if installed, else hf.

Usage:
    model = LocalModel(**MODELS["Qwen3-4B"])
    model.load()
    text, input_tokens, output_tokens, seconds = model.generate(messages)
"""

from __future__ import annotations

import gc
import json
import os
import time
from typing import Any, Optional
import urllib.request
import urllib.error

from datamate.evaluation.question_log import model_call

import torch

MODELS: dict[str, dict[str, Any]] = {
    "Qwen3-4B": {"model_id": "Qwen/Qwen3-4B-Instruct-2507", "family": "qwen"},
    "Qwen3-4B-4bit": {"model_id": "Qwen/Qwen3-4B-Instruct-2507", "family": "qwen", "load_in_4bit": True},
    "Qwen2.5-1.5B": {"model_id": "Qwen/Qwen2.5-1.5B-Instruct", "family": "qwen"},
    "Qwen2.5-7B": {"model_id": "Qwen/Qwen2.5-7B-Instruct", "family": "qwen"},
    "Qwen2.5-7B-4bit": {"model_id": "Qwen/Qwen2.5-7B-Instruct", "family": "qwen", "load_in_4bit": True},
    "Qwen2.5-7B-AWQ": {"model_id": "Qwen/Qwen2.5-7B-Instruct-AWQ", "family": "qwen"},
    "Qwen2.5-14B": {"model_id": "Qwen/Qwen2.5-14B-Instruct", "family": "qwen"},
    "Qwen2.5-14B-4bit": {"model_id": "Qwen/Qwen2.5-14B-Instruct", "family": "qwen", "load_in_4bit": True},
    "Qwen2.5-14B-AWQ": {"model_id": "Qwen/Qwen2.5-14B-Instruct-AWQ", "family": "qwen"},
    "Phi-4-mini": {"model_id": "microsoft/Phi-4-mini-instruct", "family": "phi"},
    "Gemma-4-E2B": {"model_id": "google/gemma-4-E2B-it", "family": "gemma4"},
}
DEFAULT_MODEL = "Qwen3-4B"
# Default to "auto" to leverage vLLM API / in-process vLLM if available, falling back to HF cleanly.
DEFAULT_BACKEND = "auto"
BACKENDS = ("hf", "vllm", "vllm_api", "auto")
# Seconds one parser request may take on the server. With eight workers sending at once to a
# slower card (16 GB, inside Docker) the first requests queue past 30 s, and a timeout is an
# abstain; a long wait only costs time on the questions that would have been lost.
PARSE_TIMEOUT = 120
LORA_NAME = "datamate"  # adapter name on a vLLM server: --enable-lora --lora-modules datamate=<adapter dir>
# Increased from 160 to 320: complex QuerySpecs (multi-filter, long names) take ~140-220 tokens;
# JsonClosureStoppingCriteria stops immediately when closed, so simple queries still finish in 40-70 tokens!
MAX_NEW_TOKENS = 320
# The parser prompt runs ~5.3k-6.3k tokens, plus a few hundred per repair turn; the model
# takes far more, and at 8k the KV cache of a 4B model is under 1.5 GB.
MAX_PROMPT_TOKENS = 8192


def heal_truncated_json(text: str) -> str:
    """Heal a JSON string that was truncated mid-generation due to max_tokens limit."""
    import re
    start = text.find("{")
    if start == -1:
        return text
    text = text[start:].strip()

    # Strip trailing markdown fences if present
    text = re.sub(r"```.*$", "", text, flags=re.DOTALL).strip()

    stack = []
    in_string = False
    escape = False

    for ch in text:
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
            if ch in ("{", "["):
                stack.append(ch)
            elif ch in ("}", "]"):
                if stack:
                    top = stack[-1]
                    if (top == "{" and ch == "}") or (top == "[" and ch == "]"):
                        stack.pop()

    # If cut off inside a string, close the string
    if in_string:
        text += '"'

    # Remove any trailing incomplete key/value separators like ': ', or trailing commas ', '
    text = text.rstrip()
    while text.endswith((",", ":", " ")):
        text = text[:-1].rstrip()

    # If it ends with an unvalued key (e.g. `{"a": 1, "b"` -> strip `"b"`)
    dangling_key = re.search(r',\s*"[^"]*"\s*$', text)
    if dangling_key:
        text = text[:dangling_key.start()].rstrip()

    # Close remaining brackets and braces in LIFO order
    while stack:
        opener = stack.pop()
        if opener == "{":
            text += "}"
        elif opener == "[":
            text += "]"

    return text


class JsonClosureStoppingCriteria:
    """Stops generation immediately when the top-level JSON object '{...}' is fully closed."""

    def __init__(self, tokenizer: Any, prompt_len: int):
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len
        self._step = 0
        self._closing_tokens = set()
        for ch in ("}", "\n", "}\n", "\n\n", " }", "}\""):
            try:
                encoded = tokenizer.encode(ch, add_special_tokens=False)
                if encoded:
                    self._closing_tokens.add(encoded[-1])
            except Exception:
                pass
        if getattr(tokenizer, "eos_token_id", None) is not None:
            self._closing_tokens.add(tokenizer.eos_token_id)

    def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
        self._step += 1
        gen_ids = input_ids[0][self.prompt_len:]
        if len(gen_ids) < 6:
            return False

        last_tok = int(input_ids[0][-1])
        # Fast check: skip CPU decode unless last token is a candidate closure or every 4 steps
        if self._step % 4 != 0 and last_tok not in self._closing_tokens:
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


def extract_closed_json(text: str) -> Optional[str]:
    """Helper to cut off text at first closed JSON object '{...}', with healing if truncated."""
    first_brace = text.find("{")
    if first_brace == -1:
        return None
    open_cnt = 0
    in_string = False
    escape = False
    for i, ch in enumerate(text[first_brace:], start=first_brace):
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
                    return text[first_brace:i + 1]
    return heal_truncated_json(text[first_brace:])


class LocalModel:
    """Multi-backend LLM runner: vLLM (in-process or HTTP API) with HuggingFace fallback."""

    def __init__(self, model_id: str, family: str, load_in_4bit: bool = False, load_in_8bit: bool = False,
                 max_new_tokens: int = MAX_NEW_TOKENS, assistant_model_id: Optional[str] = None,
                 lora_path: Optional[str] = None, backend: str = DEFAULT_BACKEND,
                 vllm_url: Optional[str] = None, gpu_memory_utilization: float = 0.85):
        self.model_id = model_id
        self.family = family
        self.load_in_4bit = load_in_4bit
        self.load_in_8bit = load_in_8bit
        self.max_new_tokens = max_new_tokens
        self.assistant_model_id = assistant_model_id
        self.lora_path = lora_path
        self.backend = backend
        self.vllm_url = vllm_url or os.environ.get("VLLM_API_BASE")
        self.gpu_memory_utilization = gpu_memory_utilization
        
        self.active_backend = "hf"
        # Held by the question being answered when several run at once (pipeline.answer_all):
        # released while this question waits on the vLLM server, so the others can run P0.
        self.outside: Optional[Any] = None
        self.model: Any = None
        self.tokenizer: Any = None
        self.assistant_model: Any = None
        self.vllm_engine: Any = None

    def load(self) -> None:
        # 1. Check if vLLM HTTP API is requested or running
        if self.backend == "vllm_api" or (self.backend == "auto" and self.vllm_url):
            url = self.vllm_url or "http://localhost:8000/v1"
            if self._check_vllm_api_available(url):
                print(f"[LLM] Connected to external vLLM API server at {url} (High-Speed Mode)")
                self.active_backend = "vllm_api"
                self.vllm_url = url
                return
            elif self.backend == "vllm_api":
                raise ConnectionError(f"Cannot connect to vLLM API server at {url}")

        # 2. Check if embedded vLLM can be loaded
        if self.backend in ("vllm", "auto"):
            try:
                from vllm import LLM, SamplingParams
                print(f"[LLM] Loading in-process vLLM engine for {self.model_id} (PagedAttention acceleration)...")
                vllm_kwargs: dict[str, Any] = {
                    "model": self.model_id,
                    "tensor_parallel_size": 1,
                    "gpu_memory_utilization": self.gpu_memory_utilization,
                    # The parser prompt is ~5.3k tokens (up to ~6.3k): a 4096 cap would refuse
                    # nearly every question.
                    "max_model_len": MAX_PROMPT_TOKENS + self.max_new_tokens,
                    "trust_remote_code": False,
                }
                if self.load_in_4bit:
                    vllm_kwargs["quantization"] = "bitsandbytes"
                    vllm_kwargs["load_format"] = "bitsandbytes"
                elif "AWQ" in self.model_id.upper():
                    vllm_kwargs["quantization"] = "awq"
                    
                if self.lora_path:
                    vllm_kwargs["enable_lora"] = True
                    vllm_kwargs["max_lora_rank"] = 64

                self.vllm_engine = LLM(**vllm_kwargs)
                self.active_backend = "vllm"
                print(f"[LLM] vLLM engine loaded successfully!")
                return
            except ImportError:
                if self.backend == "vllm":
                    raise ImportError("vllm is not installed. Run 'pip install vllm' or use backend='hf'")
                # Fall back to HF when backend is auto
                pass
            except Exception as e:
                if self.backend == "vllm":
                    raise  # asked for vLLM by name: a silent switch would mislabel the run
                print(f"[LLM] In-process vLLM initialization failed ({e}), falling back to HuggingFace...")

        # 3. Native HuggingFace Backend
        self._load_huggingface()

    def _check_vllm_api_available(self, url: str) -> bool:
        try:
            req = urllib.request.Request(f"{url.rstrip('/')}/models", headers={"User-Agent": "DataMateClient"})
            with urllib.request.urlopen(req, timeout=1.5) as resp:
                return resp.status == 200
        except Exception:
            return False

    def _load_huggingface(self) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.active_backend = "hf"
        print(f"[LLM] Loading HuggingFace model {self.model_id}...")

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
            print(f"[LLM] LoRA adapter merged from {self.lora_path}")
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
        """Free GPU memory."""
        self.model = self.tokenizer = self.assistant_model = self.vllm_engine = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def generate(self, messages: list[dict[str, str]], stop_on_json: bool = True) -> tuple[str, int, int, float]:
        """Dispatch generation to active backend."""
        if self.active_backend == "vllm_api":
            if self.outside is None:
                return self._generate_vllm_api(messages)
            self.outside.release()
            try:
                return self._generate_vllm_api(messages)
            finally:
                self.outside.acquire()
        elif self.active_backend == "vllm":
            result = self._generate_vllm_local(messages, stop_on_json=stop_on_json)
        else:
            result = self._generate_hf(messages, stop_on_json=stop_on_json)
        model_call(self.model_id, result[0])
        return result

    def _generate_vllm_api(self, messages: list[dict[str, str]]) -> tuple[str, int, int, float]:
        started = time.perf_counter()
        url = f"{self.vllm_url.rstrip('/')}/chat/completions"
        payload = {
            # The server serves the adapter under LORA_NAME (--lora-modules); asking for the
            # base model's id would score the base model under the adapter's name.
            "model": LORA_NAME if self.lora_path else self.model_id,
            "messages": messages,
            "max_tokens": self.max_new_tokens,
            "temperature": 0.0,
            "stop": ["\n\n\n", "<|im_end|>"]
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
        
        with urllib.request.urlopen(req, timeout=PARSE_TIMEOUT) as resp:
            res_json = json.loads(resp.read().decode("utf-8"))
            
        choice = res_json["choices"][0]
        text = choice["message"]["content"]
        model_call(payload["model"], text)
        usage = res_json.get("usage", {})
        in_tokens = usage.get("prompt_tokens", 0)
        out_tokens = usage.get("completion_tokens", 0)
        
        closed_json = extract_closed_json(text)
        final_text = closed_json if closed_json else text
        return final_text, in_tokens, out_tokens, time.perf_counter() - started

    def _generate_vllm_local(self, messages: list[dict[str, str]], stop_on_json: bool = True) -> tuple[str, int, int, float]:
        from vllm import SamplingParams
        from vllm.lora.request import LoRARequest

        started = time.perf_counter()
        tokenizer = self.vllm_engine.get_tokenizer()
        prompt_str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        in_tokens = len(tokenizer.encode(prompt_str))
        
        stop_words = ["<|im_end|>", "<|endoftext|>"]
        sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=self.max_new_tokens,
            stop=stop_words,
        )
        lora_req = LoRARequest("adapter", 1, self.lora_path) if self.lora_path else None
        
        outputs = self.vllm_engine.generate([prompt_str], sampling_params, lora_request=lora_req, use_tqdm=False)
        out_text = outputs[0].outputs[0].text
        out_tokens = len(outputs[0].outputs[0].token_ids)
        
        if stop_on_json:
            closed = extract_closed_json(out_text)
            if closed:
                out_text = closed
                
        return out_text, in_tokens, out_tokens, time.perf_counter() - started

    def _generate_hf(self, messages: list[dict[str, str]], stop_on_json: bool = True) -> tuple[str, int, int, float]:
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
        if self.active_backend != "hf":
            raise RuntimeError("sample() runs on the HuggingFace backend only")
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
