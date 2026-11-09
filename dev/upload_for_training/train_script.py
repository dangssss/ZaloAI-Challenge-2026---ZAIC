"""
VERA-SQL Lite: Stable Qwen SFT Fine-Tuning Script
=================================================
Được tối ưu hóa chạy ổn định trên Google Colab T4 hoặc Kaggle.
- Sử dụng trực tiếp HuggingFace Trainer chuẩn (không phụ thuộc vào wrapper trl).
- Lượng tử hóa 4-bit NF4 QLoRA giúp tiết kiệm VRAM và chạy cực nhanh (~10-15 phút).
- Cơ chế Masked Loss (chỉ tính loss trên câu trả lời của trợ lý).
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path

def run_finetune(
    base_model: str = "Qwen/Qwen2.5-3B-Instruct",
    dataset_file: str = "verified_sft_dataset.jsonl",
    output_dir: str = "qwen_lora_output",
    epochs: int = 2,
    batch_size: int = 2,
    grad_accum: int = 8,
    learning_rate: float = 2e-4,
    max_length: int = 1024
):
    print("=" * 60)
    print("🚀 VERA-SQL LITE: QWEN SFT FINE-TUNING PIPELINE")
    print("=" * 60)
    print(f"Base Model:       {base_model}")
    print(f"Dataset File:     {dataset_file}")
    print(f"Output Directory: {output_dir}")
    print(f"Epochs:           {epochs}")
    print(f"Effective Batch:  {batch_size * grad_accum}")
    print(f"Learning Rate:    {learning_rate}")
    print("=" * 60)

    import torch
    from transformers import (
        AutoTokenizer,
        AutoModelForCausalLM,
        TrainingArguments,
        Trainer,
        DataCollatorForSeq2Seq,
        BitsAndBytesConfig
    )
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType
    from datasets import Dataset

    # 1. Device check
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Please enable GPU runtime (T4 GPU).")

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"Running on GPU: {gpu_name} ({vram_gb:.2f} GB VRAM)")

    # 2. Tokenizer
    print("\n[1/5] Loading Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 3. Model Loading with 4-bit NF4 Quantization
    print("\n[2/5] Loading Base Model with NF4 4-bit Quantization...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        bnb_4bit_use_double_quant=True
    )

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True
    )
    model = prepare_model_for_kbit_training(model)

    # 4. LoRA Setup
    print("\n[3/5] Setting up LoRA Adapter...")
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

    # 5. Dataset Loading with Masked Loss
    print(f"\n[4/5] Preparing Dataset from {dataset_file}...")
    if not os.path.exists(dataset_file):
        raise FileNotFoundError(f"Dataset file {dataset_file} not found!")

    records = []
    with open(dataset_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    print(f"Loaded {len(records)} verified samples.")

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

    # 6. Training Configuration
    print("\n[5/5] Launching SFT Training...")
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=20,
        logging_steps=10,
        save_strategy="epoch",
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        gradient_checkpointing=True,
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
    print(f"\nTraining completed in {(time.time() - start_t) / 60:.2f} minutes!")

    # 7. Save Artifacts
    print(f"\nSaving LoRA adapter to {output_dir}...")
    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("All weights saved successfully!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--dataset", type=str, default="verified_sft_dataset.jsonl")
    parser.add_argument("--output-dir", type=str, default="qwen_lora_output")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    args = parser.parse_args()

    run_finetune(
        base_model=args.base_model,
        dataset_file=args.dataset,
        output_dir=args.output_dir,
        epochs=args.epochs,
        learning_rate=args.lr
    )
