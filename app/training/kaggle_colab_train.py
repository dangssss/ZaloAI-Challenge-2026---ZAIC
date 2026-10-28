"""
VERA-SQL Lite: Colab & Kaggle Fine-Tuning Pipeline for Qwen
============================================================
Hệ thống huấn luyện LoRA / QLoRA cho mô hình Qwen (Qwen2.5-3B-Instruct hoặc Qwen3-4B)
trên Google Colab (miễn phí T4 GPU) hoặc Kaggle (2x T4).

Cách sử dụng:
1. Tải file verified_sft_dataset.jsonl lên Colab/Kaggle
2. Cài đặt thư viện:
   pip install -q -U torch transformers peft trl datasets accelerate bitsandbytes
3. Chạy script này:
   python kaggle_colab_train.py --base-model Qwen/Qwen2.5-3B-Instruct --epochs 2
4. Tải thư mục weights `app/models/qwen_lora` về đặt vào dự án.
"""

import os
import sys
import argparse
from pathlib import Path

def run_finetune(
    base_model: str = "Qwen/Qwen2.5-3B-Instruct",
    dataset_file: str = "verified_sft_dataset.jsonl",
    output_dir: str = "qwen_lora_output",
    epochs: int = 2,
    batch_size: int = 4,
    grad_accum: int = 4,
    learning_rate: float = 2e-4
):
    print("=" * 60)
    print("  VERA-SQL LITE: QWEN SFT FINE-TUNING PIPELINE")
    print("=" * 60)
    print(f"Base Model:       {base_model}")
    print(f"Dataset File:     {dataset_file}")
    print(f"Output Directory: {output_dir}")
    print(f"Epochs:           {epochs}")
    print(f"Effective Batch:  {batch_size * grad_accum}")
    print(f"Learning Rate:    {learning_rate}")
    print("=" * 60)

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from datasets import load_dataset
    from trl import SFTTrainer

    # 1. Device check
    if not torch.cuda.is_available():
        print("[ERROR] CUDA is not available. Please enable GPU runtime in Colab/Kaggle.")
        return

    gpu_name = torch.cuda.get_device_name(0)
    print(f"Running on GPU: {gpu_name} (VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB)")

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
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    # 5. Dataset Loading
    print("\n[4/5] Loading Dataset...")
    if not os.path.exists(dataset_file):
        raise FileNotFoundError(f"Dataset file {dataset_file} not found!")

    dataset = load_dataset("json", data_files=dataset_file, split="train")
    print(f"Loaded {len(dataset)} verified samples.")

    # 6. Training Configuration
    print("\n[5/5] Launching SFT Training...")
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        logging_steps=10,
        save_strategy="epoch",
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        report_to="none"
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        peft_config=peft_config,
        dataset_text_field="messages",
        max_seq_length=2048,
        tokenizer=tokenizer,
        args=training_args
    )

    trainer.train()

    # 7. Save Artifacts
    print(f"\nTraining completed! Saving LoRA adapter to {output_dir}...")
    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("All weights saved successfully!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--dataset", type=str, default="verified_sft_dataset.jsonl")
    parser.add_argument("--output-dir", type=str, default="app/models/qwen_lora")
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
