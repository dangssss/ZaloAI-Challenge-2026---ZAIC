"""
Local LLM Inference Client (VERA-SQL Lite / DataMate 2.0)
=========================================================
Supports:
1. Qwen2.5-7B-Instruct native BF16 (Optimized for RTX 4060 Ti 16GB VRAM & RTX 5090).
2. Qwen2.5-1.5B-Instruct LoRA checkpoint adapter.
3. Fast fallback when running in deterministic CPU-only mode.
"""

import os
import sys
import json
from typing import Optional, Dict, Any, Tuple, List
from pathlib import Path

class LocalLLMClient:
    def __init__(self, model_name_or_dir: Optional[str] = None):
        self.model_identifier = model_name_or_dir or os.environ.get("DATAMATE_MODEL")
        if not self.model_identifier:
            lora_path = Path(__file__).resolve().parent / "models" / "qwen_lora"
            self.model_identifier = str(lora_path) if lora_path.exists() else "Qwen/Qwen2.5-7B-Instruct"

        self.model = None
        self.tokenizer = None
        self._is_loaded = False
        self.device = "cpu"

    def load_if_available(self):
        if self._is_loaded:
            return
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForCausalLM

            # Detect hardware capabilities
            cuda_avail = torch.cuda.is_available()
            if cuda_avail:
                gpu_name = torch.cuda.get_device_name(0)
                vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                print(f"[LLM] Target GPU: {gpu_name} ({vram_gb:.1f} GB VRAM detected)")
                self.device = "cuda:0"
                # RTX 4060 (sm_89) and RTX 5090 (sm_120) both have native BF16 hardware acceleration
                use_bf16 = torch.cuda.is_bf16_supported()
                torch_dtype = torch.bfloat16 if use_bf16 else torch.float16
            else:
                print("[LLM] CUDA not detected; running in CPU mode.")
                self.device = "cpu"
                torch_dtype = torch.float32

            model_path = Path(self.model_identifier)
            adapter_cfg_path = model_path / "adapter_config.json" if model_path.exists() else None

            if adapter_cfg_path and adapter_cfg_path.exists():
                # Mode A: LoRA Adapter
                from peft import PeftModel
                with open(adapter_cfg_path, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                base_name = cfg.get("base_model_name_or_path", "Qwen/Qwen2.5-1.5B-Instruct")
                print(f"[LLM] Loading Base '{base_name}' + LoRA Adapter from {model_path}...")
                self.tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
                base_model = AutoModelForCausalLM.from_pretrained(
                    base_name,
                    device_map="auto" if cuda_avail else None,
                    torch_dtype=torch_dtype,
                    attn_implementation="sdpa" if cuda_avail else None,
                    low_cpu_mem_usage=True
                )
                self.model = PeftModel.from_pretrained(base_model, str(model_path))
            else:
                # Mode B: Full Native Model (e.g. Qwen/Qwen2.5-7B-Instruct on RTX 4060 16GB)
                print(f"[LLM] Loading native model '{self.model_identifier}' (dtype={torch_dtype})...")
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_identifier, trust_remote_code=True)
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_identifier,
                    device_map="auto" if cuda_avail else None,
                    torch_dtype=torch_dtype,
                    attn_implementation="sdpa" if cuda_avail else None,
                    low_cpu_mem_usage=True
                )

            self.model.eval()
            self._is_loaded = True
            print("[LLM] Model loaded and ready for offline inference!")
        except Exception as e:
            print(f"[INFO] Local LLM not initialized: {e}. Deterministic execution will be prioritized.")

    def predict_typed_ir(
        self,
        question: str,
        business_id: str = "",
        as_of_date: str = "",
        table_names: Optional[List[str]] = None,
        schema_summary: Optional[Dict[str, Any]] = None,
        schema_info: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """
        Generates structured query intent / plan rather than raw arithmetic guesses.
        """
        if not self._is_loaded:
            return None
        try:
            rel_tbls = table_names or (list(schema_summary.keys()) if schema_summary else [])
            schema_json = json.dumps(schema_summary, ensure_ascii=False) if schema_summary else (schema_info or "{}")
            user_content = (
                f"Doanh nghiệp: {business_id}\n"
                f"Ngày tham chiếu (as_of_date): {as_of_date}\n"
                f"Các bảng liên quan: {rel_tbls}\n"
                f"Schema liên quan: {schema_json}\n"
                f"Câu hỏi: {question}"
            )

            messages = [
                {
                    "role": "system",
                    "content": "Bạn là chuyên gia phân tích dữ liệu DataMate. Phân tích câu hỏi tiếng Việt của doanh nghiệp SME và sinh Typed Query Plan chuẩn JSON để DuckDB thực thi."
                },
                {"role": "user", "content": user_content}
            ]
            text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=150,
                do_sample=False
            )
            response = self.tokenizer.decode(outputs[0][len(inputs.input_ids[0]):], skip_special_tokens=True)
            start = response.find("{")
            end = response.rfind("}")
            if start != -1 and end != -1:
                return json.loads(response[start:end+1])
        except Exception:
            pass
        return None
