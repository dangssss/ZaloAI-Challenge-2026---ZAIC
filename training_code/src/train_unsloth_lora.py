"""QLoRA fine-tuning of the parser with Unsloth, on rejection_sample_rft.py's data.

Runs in its own environment (.cache/venv-train): Unsloth pins other transformers /
huggingface-hub versions than the pipeline uses, so it is kept out of .venv.

    .cache/venv-train/Scripts/python.exe demo_lab/scripts/train_unsloth_lora.py --dataset <folder>/data.jsonl
    python demo_lab/scripts/run_pipeline.py --split validation --lora-path demo_lab/checkpoints/<folder name>

The adapter goes to demo_lab/checkpoints/ (git-ignored: tens of MB of weights); the
data stays under .cache/ because it holds train questions. The run log
(demo_lab/logs/<time>_train_lora/, runlog.py) holds the console, one "train_step" event per
trainer log (loss, learning rate, grad norm, epoch), stage times (model load, train, save),
CPU / RAM / GPU memory every 2 s, and the summary.

Each example is the pipeline's own chat (system + user prompt, ~5k tokens) and the
spec as the assistant reply; the loss covers the reply only. The base model is
trained in bf16, the same weights the pipeline serves, so the adapter learns against
the model it will be merged into; --bits 4 (QLoRA) is the fallback for a smaller GPU.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demo_lab.runlog import current, logged_run  # noqa: E402  stdlib only: safe in the training environment

BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
CHECKPOINTS = Path(__file__).resolve().parents[1] / "checkpoints"
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def read_examples(path: Path) -> list[dict]:
    """prompt / completion pairs in chat form, as TRL trains them with completion-only loss."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [{"prompt": row["messages"], "completion": [{"role": "assistant", "content": row["reply"]}]}
            for row in rows]


@logged_run("train_lora")
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None,
                        help="adapter folder (default: demo_lab/checkpoints/<dataset folder name>)")
    parser.add_argument("--model-name", default=BASE_MODEL)
    parser.add_argument("--max-seq-len", type=int, default=6400)
    parser.add_argument("--epochs", type=float, default=2)
    # 1 x 32 = the batch of 32 finetune-20261101T085548Z was trained with (4 x 8), a quarter of the VRAM per step.
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--rank", type=int, default=16)
    # 16: train on the same bf16 weights the pipeline serves; 4 (QLoRA) only if VRAM runs out.
    parser.add_argument("--bits", type=int, default=16, choices=[4, 16])
    opts = parser.parse_args()
    output = opts.output or CHECKPOINTS / opts.dataset.parent.name

    # Unsloth writes generated trainer code to ./unsloth_compiled_cache by default; keep it
    # under .cache/ so a run from the repository root leaves nothing outside demo_lab.
    os.environ.setdefault("UNSLOTH_COMPILE_LOCATION", str(ROOT / ".cache" / "unsloth_compiled_cache"))
    run = current()
    run.metric(base_model=opts.model_name, bits=opts.bits, epochs=opts.epochs, lr=opts.lr, rank=opts.rank,
               batch_size=opts.batch_size, grad_accum=opts.grad_accum, max_seq_len=opts.max_seq_len,
               dataset=str(opts.dataset), output=str(output))
    with run.stage("model_load"):
        from unsloth import FastLanguageModel  # must come before transformers / trl

        from datasets import Dataset
        from transformers import TrainerCallback
        from trl import SFTConfig, SFTTrainer

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=opts.model_name, max_seq_length=opts.max_seq_len, dtype=None,
            load_in_4bit=opts.bits == 4, use_exact_model_name=True)  # quantize the cached weights, no other repo
        model = FastLanguageModel.get_peft_model(
            model, r=opts.rank, lora_alpha=2 * opts.rank, lora_dropout=0, bias="none",
            target_modules=TARGET_MODULES, use_gradient_checkpointing="unsloth", random_state=3407)

    class RunLogCallback(TrainerCallback):
        """Each trainer log (every logging_steps: loss, learning rate, grad norm, epoch) as a run event."""

        def on_log(self, args, state, control, logs=None, **kwargs):
            run.event("train_step", step=state.global_step, max_steps=state.max_steps, **(logs or {}))

    dataset = Dataset.from_list(read_examples(opts.dataset))
    print(f"{len(dataset)} examples from {opts.dataset}", flush=True)
    config = SFTConfig(
        output_dir=str(opts.dataset.parent / "trainer"),  # trainer scratch stays beside the data
        per_device_train_batch_size=opts.batch_size, gradient_accumulation_steps=opts.grad_accum, num_train_epochs=opts.epochs, learning_rate=opts.lr,
        lr_scheduler_type="cosine", warmup_ratio=0.05, weight_decay=0.0, optim="adamw_8bit", bf16=True,
        logging_steps=5, save_strategy="no", report_to=[], seed=3407,
        max_length=opts.max_seq_len, completion_only_loss=True)
    trainer = SFTTrainer(model=model, processing_class=tokenizer, train_dataset=dataset, args=config,
                         callbacks=[RunLogCallback()])
    started = time.perf_counter()
    with run.stage("train"):
        result = trainer.train()
    with run.stage("save"):
        model.save_pretrained(str(output))
        tokenizer.save_pretrained(str(output))
    summary = {"base_model": opts.model_name, "bits": opts.bits, "examples": len(dataset), "epochs": opts.epochs,
               "lr": opts.lr, "rank": opts.rank, "grad_accum": opts.grad_accum, "train_loss": result.training_loss,
               "seconds": round(time.perf_counter() - started, 1), "log": trainer.state.log_history}
    (output / "training.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    run.metric(examples=len(dataset), train_loss=result.training_loss, steps=trainer.state.global_step,
               train_seconds=summary["seconds"])
    print(json.dumps({k: v for k, v in summary.items() if k != "log"}), "->", output)


if __name__ == "__main__":
    main()
