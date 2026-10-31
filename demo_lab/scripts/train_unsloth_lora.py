"""Fast QLoRA Fine-Tuning Script with Unsloth / Hugging Face for DataMate QuerySpec.

Features:
- 4-bit Quantization (bitsandbytes / Unsloth) - fits in 8GB - 16GB VRAM.
- Automatically trains on JSON QuerySpec completions generated from rejection sampling.
- Optimized for Qwen2.5-14B, Qwen2.5-7B, or Qwen3-4B.

Usage:
    python -m demo_lab.scripts.train_unsloth_lora --dataset data/rft_lora_train.jsonl --output checkpoints/qwen_lora
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Qwen LoRA on verified QuerySpec data")
    parser.add_argument("--dataset", type=Path, default=ROOT / "data" / "rft_lora_train.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "checkpoints" / "qwen_lora")
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-14B-Instruct")
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    opts = parser.parse_args()

    print(f"Loading dataset from {opts.dataset}...")
    if not opts.dataset.exists():
        print(f"Error: dataset {opts.dataset} does not exist. Run rejection_sample_rft.py first!")
        return

    # Check if Unsloth is available, otherwise use PEFT + TRL standard pipeline
    try:
        from unsloth import FastLanguageModel
        use_unsloth = True
        print("Using Unsloth (Ultra-fast QLoRA)...")
    except ImportError:
        use_unsloth = False
        print("Unsloth not installed, falling back to HuggingFace TRL / PEFT...")

    if use_unsloth:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=opts.model_name,
            max_seq_length=opts.max_seq_len,
            dtype=None,
            load_in_4bit=True,
        )

        model = FastLanguageModel.get_peft_model(
            model,
            r=16,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_alpha=32,
            lora_dropout=0,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=3407,
        )
    else:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        tokenizer = AutoTokenizer.from_pretrained(opts.model_name)
        model = AutoModelForCausalLM.from_pretrained(
            opts.model_name,
            quantization_config=bnb_config,
            device_map="auto",
        )
        model = prepare_model_for_kbit_training(model)
        peft_config = LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, peft_config)

    # Format dataset
    from datasets import Dataset
    data = []
    with open(opts.dataset, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            # Standard Alpaca / Instruct format
            text = f"<|im_start|>user\n{item['prompt']}<|im_end|>\n<|im_start|>assistant\n{item['completion']}<|im_end|>"
            data.append({"text": text})

    dataset = Dataset.from_list(data)
    print(f"Loaded {len(dataset)} training examples.")

    from transformers import TrainingArguments
    from trl import SFTTrainer

    training_args = TrainingArguments(
        output_dir=str(opts.output),
        per_device_train_batch_size=opts.batch_size,
        gradient_accumulation_steps=opts.grad_accum,
        warmup_steps=10,
        num_train_epochs=opts.epochs,
        learning_rate=opts.lr,
        fp16=False,
        bf16=True,
        logging_steps=5,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        seed=3407,
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=opts.max_seq_len,
        args=training_args,
    )

    print("Starting LoRA fine-tuning...")
    trainer.train()

    print(f"Saving LoRA weights to {opts.output}...")
    model.save_pretrained(str(opts.output))
    tokenizer.save_pretrained(str(opts.output))
    print("Done! You can now load this LoRA adapter directly in demo_lab/llm/local_model.py!")


if __name__ == "__main__":
    main()
