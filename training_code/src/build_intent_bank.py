"""The bank of guard/intent_view.py for an encoder that was not trained here (a baseline).

train_jepa_intent.py writes the bank of the encoder it trains. To compare with the encoder
as downloaded, this copies the encoder folder's files and embeds the anchors of
.cache/datamate_lab/jepa/labels.json with it.

    python training_code/src/build_intent_bank.py --encoder models/multilingual-e5-small --output .cache/datamate_lab/jepa/e5-base
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--encoder", type=Path, required=True)
    args.add_argument("--output", type=Path, required=True)
    args.add_argument("--labels", type=Path, default=ROOT / ".cache" / "datamate_lab" / "jepa" / "labels.json")
    opts = args.parse_args()
    opts.output.mkdir(parents=True, exist_ok=True)
    for item in opts.encoder.iterdir():
        if item.is_file() and item.suffix in {".json", ".safetensors", ".model"}:
            shutil.copy2(item, opts.output / item.name)
    meta = json.loads(opts.labels.read_text(encoding="utf-8"))
    anchors = meta["anchors"]
    bank = {"shared": meta["shared"], "classes": [a["label"] for a in anchors], "shops": [a["shop"] for a in anchors],
            "questions": [a["question"] for a in anchors], "k": 5, "floor": 0.8}
    (opts.output / "bank.json").write_text(json.dumps(bank, ensure_ascii=False), encoding="utf-8")
    torch.save(torch.zeros(len(anchors), 1), opts.output / "bank.pt")  # placeholder so IntentView loads
    from datamate.guard.intent_view import IntentView
    view = IntentView(opts.output)
    vectors = torch.cat([view.embed([a["question"] for a in anchors[i:i + 128]]) for i in range(0, len(anchors), 128)])
    torch.save(vectors, opts.output / "bank.pt")
    print(len(anchors), "anchors embedded ->", opts.output)


if __name__ == "__main__":
    main()
