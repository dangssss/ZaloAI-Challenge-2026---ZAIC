"""Colab entrypoint for the corrected, business-held-out plan dataset.

Example in Colab:
  python colab_train_verified.py --data-dir verified_plan_split \
      --base-model Qwen/Qwen2.5-1.5B-Instruct --output-dir qwen_lora_verified

The validation split is passed to Trainer.  It is a business-level holdout,
so validation loss is a useful regression signal; it is not the competition PA.
"""
import argparse
import json
from pathlib import Path


def run(args):
    import torch
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                              DataCollatorForSeq2Seq, Trainer, TrainingArguments)
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a Colab GPU runtime before training.")
    data_dir = Path(args.data_dir)
    files = {"train": str(data_dir / "train.jsonl"), "validation": str(data_dir / "validation.jsonl")}
    ds = load_dataset("json", data_files=files)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_compute_dtype=compute_dtype,
                                               bnb_4bit_use_double_quant=True),
        device_map="auto", trust_remote_code=True)
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha,
        lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))

    def encode(example):
        messages = example["messages"]
        prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
        full = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        prompt_ids = tokenizer(prompt, add_special_tokens=False, truncation=True, max_length=args.max_length)["input_ids"]
        full_ids = tokenizer(full, add_special_tokens=False, truncation=True, max_length=args.max_length)["input_ids"]
        labels = list(full_ids)
        for i in range(min(len(prompt_ids), len(labels))):
            labels[i] = -100
        return {"input_ids": full_ids, "attention_mask": [1] * len(full_ids), "labels": labels}

    tokenized = ds.map(encode, remove_columns=["messages"], desc="Tokenizing")
    use_bf16 = torch.cuda.is_bf16_supported()
    train_kwargs = dict(
        output_dir=args.output_dir, num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum, learning_rate=args.lr,
        warmup_ratio=0.05, lr_scheduler_type="cosine", logging_steps=10,
        evaluation_strategy="steps", eval_steps=100, save_strategy="steps", save_steps=100,
        save_total_limit=2, load_best_model_at_end=True, metric_for_best_model="eval_loss",
        greater_is_better=False, report_to="none", bf16=use_bf16, fp16=not use_bf16,
    )
    try:
        training = TrainingArguments(**train_kwargs)
    except TypeError as exc:
        # Transformers 4.46+ renamed this argument to eval_strategy.
        if "evaluation_strategy" not in str(exc):
            raise
        train_kwargs["eval_strategy"] = train_kwargs.pop("evaluation_strategy")
        training = TrainingArguments(**train_kwargs)
    trainer = Trainer(model=model, args=training, train_dataset=tokenized["train"],
                      eval_dataset=tokenized["validation"],
                      data_collator=DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8,
                                                           return_tensors="pt", padding=True))
    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    metrics = trainer.evaluate()
    Path(args.output_dir, "validation_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="verified_plan_split")
    p.add_argument("--base-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--output-dir", default="qwen_lora_verified")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    run(p.parse_args())
