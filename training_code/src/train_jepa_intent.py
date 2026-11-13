"""Train the intent encoder of guard/intent_view.py: a JEPA-style objective on multilingual-e5-small.

    context encoder  f (trained)       reads the noisy view of a question
    target encoder   g = EMA of f      reads the clean question; no gradient
    predictor        p (small MLP)     maps f(view) to where g(clean) is

    loss = (1 - cos(p(f(view)), g(clean)))           predict the clean meaning in embedding space
         + LAMBDA * SupCon(f(view), kind of answer)   questions of one kind together, others apart

The prediction term is the JEPA part: the encoder learns to land a noisy question where its
clean wording is, without rewriting a word. With some three thousand questions the EMA
target alone could still let every question gather in one place, so the supervised
contrastive term (kinds of answer from P0's reasons, jepa_data.py) keeps kinds apart.

After training, the bank: every anchor (clean train question) embedded with f, with its
kind and shop, saved next to the encoder (bank.pt, bank.json) for guard/intent_view.py.

    .cache/venv-train/Scripts/python.exe training_code/src/train_jepa_intent.py \
        --data .cache/datamate_lab/jepa --base models/multilingual-e5-small --output models/intent-encoder-<time>
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

LAMBDA = 0.5
TEMPERATURE = 0.07
EMA = 0.996
MAX_LEN = 96


def pool(model, tokenizer, texts, device):
    batch = tokenizer(["query: " + t for t in texts], padding=True, truncation=True, max_length=MAX_LEN,
                      return_tensors="pt").to(device)
    out = model(**batch).last_hidden_state
    mask = batch["attention_mask"].unsqueeze(-1).float()
    return (out * mask).sum(1) / mask.sum(1)


def supcon(z, labels):
    """Supervised contrastive loss (Khosla et al.) over one batch of normalised vectors."""
    z = F.normalize(z, dim=-1)
    sim = z @ z.T / TEMPERATURE
    n = z.shape[0]
    self_mask = torch.eye(n, dtype=torch.bool, device=z.device)
    same = (labels[:, None] == labels[None, :]) & ~self_mask
    sim = sim.masked_fill(self_mask, -1e9)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    has = same.any(1)
    if not has.any():
        return z.sum() * 0
    return -(log_prob * same).sum(1)[has].div(same.sum(1)[has]).mean()


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--data", type=Path, required=True)
    args.add_argument("--base", type=Path, required=True)
    args.add_argument("--output", type=Path, required=True)
    args.add_argument("--epochs", type=float, default=3)
    args.add_argument("--batch", type=int, default=64)
    args.add_argument("--lr", type=float, default=3e-5)
    args.add_argument("--seed", type=int, default=0)
    opts = args.parse_args()
    random.seed(opts.seed)
    torch.manual_seed(opts.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    pairs = [json.loads(line) for line in (opts.data / "data.jsonl").open(encoding="utf-8")]
    labels_meta = json.loads((opts.data / "labels.json").read_text(encoding="utf-8"))
    kinds = sorted({p["label"] for p in pairs})
    kind_id = {k: i for i, k in enumerate(kinds)}

    tokenizer = AutoTokenizer.from_pretrained(opts.base)
    student = AutoModel.from_pretrained(opts.base).to(device)
    teacher = copy.deepcopy(student).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    width = student.config.hidden_size
    predictor = torch.nn.Sequential(torch.nn.Linear(width, width), torch.nn.GELU(),
                                    torch.nn.Linear(width, width)).to(device)
    params = list(student.parameters()) + list(predictor.parameters())
    optimizer = torch.optim.AdamW(params, lr=opts.lr, weight_decay=0.01)
    steps = math.ceil(len(pairs) / opts.batch * opts.epochs)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / max(1, steps // 20)) * max(0.0, 1 - s / steps))

    log, step, started = [], 0, time.time()
    student.train()
    while step < steps:
        random.shuffle(pairs)
        for i in range(0, len(pairs), opts.batch):
            if step >= steps:
                break
            batch = pairs[i:i + opts.batch]
            if len(batch) < 8:
                continue
            labels = torch.tensor([kind_id[p["label"]] for p in batch], device=device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                z = pool(student, tokenizer, [p["view"] for p in batch], device)
                with torch.no_grad():
                    target = pool(teacher, tokenizer, [p["anchor"] for p in batch], device)
                predicted = predictor(z)
            jepa = (1 - F.cosine_similarity(predicted.float(), target.float(), dim=-1)).mean()
            contrast = supcon(z.float(), labels)
            loss = jepa + LAMBDA * contrast
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
            with torch.no_grad():
                for t, s in zip(teacher.parameters(), student.parameters()):
                    t.mul_(EMA).add_(s.detach(), alpha=1 - EMA)
            step += 1
            if step % 25 == 0 or step == steps:
                row = {"step": step, "loss": round(loss.item(), 4), "jepa": round(jepa.item(), 4),
                       "supcon": round(contrast.item(), 4), "lr": scheduler.get_last_lr()[0]}
                log.append(row)
                print(json.dumps(row), flush=True)

    # The bank: every anchor embedded by the trained encoder, with its kind and shop.
    student.eval()
    anchors = labels_meta["anchors"]
    vectors = []
    with torch.no_grad():
        for i in range(0, len(anchors), 128):
            vectors.append(F.normalize(pool(student, tokenizer, [a["question"] for a in anchors[i:i + 128]], device),
                                       dim=-1).float().cpu())
    opts.output.mkdir(parents=True, exist_ok=True)
    student.save_pretrained(opts.output)
    tokenizer.save_pretrained(opts.output)
    torch.save(torch.cat(vectors), opts.output / "bank.pt")
    bank = {"shared": labels_meta["shared"], "classes": [a["label"] for a in anchors],
            "shops": [a["shop"] for a in anchors], "questions": [a["question"] for a in anchors],
            "k": 8, "floor": 0.9}
    (opts.output / "bank.json").write_text(json.dumps(bank, ensure_ascii=False), encoding="utf-8")
    summary = {"base": str(opts.base), "pairs": len(pairs), "anchors": len(anchors), "kinds": len(kinds),
               "epochs": opts.epochs, "batch": opts.batch, "lr": opts.lr, "lambda": LAMBDA,
               "temperature": TEMPERATURE, "ema": EMA, "steps": steps, "seconds": round(time.time() - started, 1),
               "log": log}
    (opts.output / "training.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "log"}), "->", opts.output)


if __name__ == "__main__":
    main()
