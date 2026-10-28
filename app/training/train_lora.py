import os
import sys
import argparse
from pathlib import Path

def train(
    base_model: str = "Qwen/Qwen2.5-1.5B-Instruct",
    dataset_path: str = "app/training/sft_round2_plan_dataset.jsonl",
    output_dir: str = "app/models/qwen_lora",
    num_epochs: int = 2,
    learning_rate: float = 1e-4,
    batch_size: int = 2,
    gradient_accumulation_steps: int = 4,
    use_qlora: bool = True
):
    print("=== VERA-SQL Lite SFT LoRA Training Setup ===")
    print(f"Base model: {base_model}")
    print(f"Dataset: {dataset_path}")
    print(f"Output directory: {output_dir}")
    print(f"Epochs: {num_epochs} | LR: {learning_rate} | QLoRA: {use_qlora}")

    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from datasets import load_dataset
        from trl import SFTTrainer
    except ImportError as e:
        print(f"\n[WARNING] Required ML dependencies not found in current environment: {e}")
        print("To run fine-tuning on a GPU server/Docker instance:")
        print("  pip install torch transformers peft trl datasets accelerate bitsandbytes")
        print("\nThe training script is fully structured and ready for submission into the contest Docker image.")
        return

    # 1. Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 2. Model Loading
    quant_config = None
    if use_qlora:
        from transformers import BitsAndBytesConfig
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True
        )

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=quant_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16
    )

    if use_qlora:
        model = prepare_model_for_kbit_training(model)

    # 3. LoRA Configuration (Section 5.5 of Plan)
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

    # 4. Dataset
    dataset = load_dataset("json", data_files=dataset_path, split="train")

    # 5. Training Arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        logging_steps=10,
        save_strategy="epoch",
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        fp16=not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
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

    print("\nStarting LoRA Fine-Tuning...")
    trainer.train()

    print(f"Saving fine-tuned adapter to {output_dir}...")
    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("Fine-tuning completed successfully!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--dataset", type=str, default="app/training/verified_sft_dataset.jsonl")
    parser.add_argument("--output-dir", type=str, default="app/models/qwen_lora")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()

    train(
        base_model=args.base_model,
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        num_epochs=args.epochs,
        learning_rate=args.lr
    )
