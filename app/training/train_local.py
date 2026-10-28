"""
VERA-SQL Lite: Local Fine-Tuning Pipeline for Qwen
==================================================
Tối ưu hóa huấn luyện trực tiếp trên GPU máy cục bộ (GTX 1660 Ti 6GB VRAM).
- Không phụ thuộc Colab/Kaggle (loại bỏ hoàn toàn lỗi lệch version và mất kết nối).
- Sử dụng Native PyTorch FP16 + PEFT LoRA (không cần bitsandbytes, tránh lỗi DLL trên Windows).
- Hỗ trợ Qwen/Qwen2.5-0.5B-Instruct (VRAM ~1.8GB, cực kỳ an toàn và ổn định) hoặc Qwen/Qwen2.5-1.5B-Instruct.
- Tự động lưu checkpoint adapter vào `app/models/qwen_lora` để LocalLLMClient tự nạp.
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path

def train_local(
    base_model: str = "Qwen/Qwen2.5-1.5B-Instruct",
    dataset_path: str = "app/training/sft_round2_plan_dataset.jsonl",
    output_dir: str = "app/models/qwen_lora",
    epochs: int = 3,
    lr: float = 2e-4,
    batch_size: int = 1,
    gradient_accumulation_steps: int = 16,
    max_length: int = 1024
):
    print("=" * 70)
    print("  VERA-SQL LITE: LOCAL QWEN LORA FINE-TUNING PIPELINE")
    print("=" * 70)
    print(f"Base Model:       {base_model}")
    print(f"Dataset File:     {dataset_path}")
    print(f"Output Directory: {output_dir}")
    print(f"Epochs:           {epochs}")
    print(f"Effective Batch:  {batch_size * gradient_accumulation_steps} (Batch: {batch_size}, Grad Accum: {gradient_accumulation_steps})")
    print(f"Learning Rate:    {lr}")
    print(f"Max Seq Length:   {max_length}")
    print("=" * 70)

    import torch
    from transformers import (
        AutoTokenizer,
        AutoModelForCausalLM,
        TrainingArguments,
        Trainer,
        DataCollatorForSeq2Seq
    )
    from peft import LoraConfig, get_peft_model, TaskType
    from datasets import Dataset

    # 1. Hardware Check
    if torch.cuda.is_available():
        device = "cuda"
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        free_vram_gb = torch.cuda.mem_get_info()[0] / (1024 ** 3)
        print(f"[GPU DETECTED] {gpu_name} | Total VRAM: {vram_gb:.2f} GB | Free VRAM: {free_vram_gb:.2f} GB")
    else:
        device = "cpu"
        print("[WARNING] CUDA not detected! Training will run on CPU (slower).")

    # 2. Tokenizer
    print(f"\n[1/5] Loading Tokenizer ({base_model})...")
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 3. Model Loading (Native FP16, NO external quantization library needed)
    print(f"\n[2/5] Loading Base Model in Native FP16...")
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map="auto" if device == "cuda" else None,
        trust_remote_code=True
    )

    # Enable input require grads for PEFT + gradient checkpointing
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    # 4. LoRA Setup
    print("\n[3/5] Applying LoRA Adapter (Rank 16, Alpha 32)...")
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    # 5. Dataset Loading & Masked Loss Formatting
    print(f"\n[4/5] Preparing Dataset from {dataset_path}...")
    if not os.path.exists(dataset_path):
        alt_path = Path("upload_for_training") / Path(dataset_path).name
        if alt_path.exists():
            dataset_path = str(alt_path)

    records = []
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    
    print(f"Loaded {len(records)} training samples.")

    def preprocess_sample(example):
        messages = example["messages"]
        prompt_text = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
        full_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)

        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        full_ids = tokenizer.encode(full_text, add_special_tokens=False)

        if len(full_ids) > max_length:
            full_ids = full_ids[:max_length]

        labels = list(full_ids)
        mask_len = min(len(prompt_ids), len(labels))
        for i in range(mask_len):
            labels[i] = -100

        return {
            "input_ids": full_ids,
            "attention_mask": [1] * len(full_ids),
            "labels": labels
        }

    hf_dataset = Dataset.from_list(records)
    tokenized_dataset = hf_dataset.map(
        preprocess_sample,
        remove_columns=["messages"],
        desc="Tokenizing dataset with assistant-only loss masking"
    )

    # 6. Training Configuration & Trainer
    print("\n[5/5] Initializing Trainer and Beginning Local Fine-Tuning...")
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_steps=20,
        logging_steps=20,
        save_strategy="epoch",
        gradient_checkpointing=True,
        fp16=(device == "cuda"),
        bf16=False,
        dataloader_pin_memory=False,
        report_to="none",
        save_total_limit=1
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True)
    )

    start_t = time.time()
    trainer.train()
    duration = time.time() - start_t
    print(f"\n[SUCCESS] Local fine-tuning completed in {duration / 60:.2f} minutes!")

    # 7. Save Adapter & Tokenizer
    os.makedirs(output_dir, exist_ok=True)
    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"LoRA adapter and tokenizer successfully saved to: {output_dir}")

    # 8. Sample Inference Test
    print("\nRunning quick local inference verification...")
    test_messages = [
        {"role": "system", "content": "Bạn là chuyên gia phân tích dữ liệu DataMate. Nhiệm vụ của bạn là hiểu câu hỏi tiếng Việt, ánh xạ vào schema doanh nghiệp và quy định nghiệp vụ để trả về kết quả chính xác."},
        {"role": "user", "content": "Doanh nghiệp: dev_003 (Cà phê)\nCâu hỏi: Tháng 11/2025 có bao nhiêu đơn hàng?"}
    ]
    test_input = tokenizer.apply_chat_template(test_messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([test_input], return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=64, do_sample=False)
    output_text = tokenizer.decode(outputs[0][len(inputs.input_ids[0]):], skip_special_tokens=True)
    print(f"Model Inference Output:\n{output_text}")
    print("\n=== Local Fine-Tuning Pipeline Complete! ===")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--dataset", type=str, default="app/training/verified_sft_dataset.jsonl")
    parser.add_argument("--output-dir", type=str, default="app/models/qwen_lora")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--max-len", type=int, default=1024)
    args = parser.parse_args()

    train_local(
        base_model=args.base_model,
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        max_length=args.max_len
    )
