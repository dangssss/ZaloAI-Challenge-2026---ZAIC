"""Writes training_code/data_manifest.json: every model and dataset the image carries (Docker guide §8).

For each file: its path inside /code, size and SHA-256, computed here from the files themselves.
Base models also carry their public source, fixed revision, release date, licence and
parameter count; a base used only for training and left out of the image
(multilingual-e5-small) lists the files needed to rebuild from it. Datasets give row counts
and their split. Run after collect_artifacts.sh, from anywhere:

    python training_code/make_manifest.py
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS, DATA = ROOT / "models", ROOT / "training_code" / "data"

BASES = [
    {"name": "Qwen/Qwen3-4B-Instruct-2507", "public_url": "https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507",
     "revision": "cdbee75f17c01a7cc42f958dc650907174af0554", "released": "2025-08-05", "license": "Apache-2.0",
     "parameters": 4022468096, "in_image": True, "folder": "Qwen3-4B-Instruct-2507",
     "use": "LLM for the three LoRA adapters and the criterion judge"},
    {"name": "intfloat/multilingual-e5-small", "public_url": "https://huggingface.co/intfloat/multilingual-e5-small",
     "revision": "614241f622f53c4eeff9890bdc4f31cfecc418b3", "released": "2023-06-30", "license": "MIT",
     "parameters": 117654272, "in_image": False, "folder": "multilingual-e5-small",
     "use": "training-only base of the intent encoder (fully fine-tuned into models/intent-encoder-latest)",
     "required_files": ["config.json", "model.safetensors", "modules.json", "1_Pooling/config.json",
                        "sentence_bert_config.json", "sentencepiece.bpe.model", "special_tokens_map.json",
                        "tokenizer.json", "tokenizer_config.json"]},
]
TRAINED = [  # folder in models/, base, kind, what it does, its data under training_code/data, its log
    ("finetune-20261106T062901Z", "Qwen/Qwen3-4B-Instruct-2507", "LoRA r=16 alpha=32", "question -> QuerySpec (served as 'datamate')",
     "datamate", "datamate_training.json"),
    ("columns-latest", "Qwen/Qwen3-4B-Instruct-2507", "LoRA r=16 alpha=32", "role of a shop column (served as 'columns')",
     "columns", "columns_training.json"),
    ("canon-latest", "Qwen/Qwen3-4B-Instruct-2507", "LoRA r=16 alpha=32", "rewrite of a noisy question (served as 'canon')",
     "canon", "canon_training.json"),
    ("intent-encoder-latest", "intfloat/multilingual-e5-small", "full fine-tuning", "second reading of a P0 answer (guard/intent_view.py)",
     "intent", "intent_training.json"),
]
# Shop split of src/datamate/evaluation/runs.py; a folder name holding one of these says which ("traits_validation").
SPLITS = ("internal_test", "validation", "test", "train")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def entry(path: Path) -> dict:
    return {"path": "/code/" + path.relative_to(ROOT).as_posix(), "size_bytes": path.stat().st_size, "sha256": sha256(path)}


def files(folder: Path, names: list[str] | None = None) -> list[dict]:
    chosen = [folder / n for n in names] if names else sorted(p for p in folder.rglob("*") if p.is_file() and ".cache" not in p.parts)
    return [entry(p) for p in chosen]


def rows(path: Path) -> int | None:
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as handle:
            return sum(1 for line in handle if line.strip())
    return None


def split_of(relative: Path) -> str:
    """The shop split a data file belongs to; the organizers' train/ folder is all "train"."""
    for part in relative.parts[1:]:
        for split in SPLITS:
            if split in part.split(".")[0]:
                return split
    return "train"


def main() -> None:
    bases = []
    for base in BASES:
        record = {k: v for k, v in base.items() if k not in ("folder", "required_files")}
        record["local_path"] = f"/code/models/{base['folder']}" if base["in_image"] else None
        record["files"] = files(MODELS / base["folder"], base.get("required_files"))
        if not base["in_image"]:
            for item in record["files"]:  # not in the image: the path is where the build machine kept it
                item["path"] = item["path"].replace("/code/", "", 1)
        bases.append(record)
    trained = []
    for folder, base, kind, use, data, log in TRAINED:
        trained.append({"name": folder, "base_model": base, "type": kind, "use": use,
                        "training_data": f"/code/training_code/data/{data}", "training_log": f"/code/training_code/logs/{log}",
                        "files": files(MODELS / folder)})
    datasets = {}
    for path in sorted(p for p in DATA.rglob("*") if p.is_file() and p.name != "SHA256SUMS"):
        relative = path.relative_to(DATA)
        group = relative.parts[0]
        record = entry(path)
        record.update({"group": group, "split": split_of(relative)})
        count = rows(path)
        if count is not None:
            record["rows"] = count
        datasets[relative.as_posix()] = record
    counts: dict[str, dict[str, int]] = {}
    for record in datasets.values():
        if "rows" in record:
            split = counts.setdefault(record["group"], {})
            split[record["split"]] = split.get(record["split"], 0) + record["rows"]
    manifest = {
        "version": "2.0.0",
        "contest": "Zalo AI Challenge 2026 - DataMate Track",
        "note": "Never trained on public or private test data (Rule 6). Paths are inside the image unless in_image is false.",
        "base_models": bases,
        "trained_models": trained,
        "jsonl_rows_by_split": counts,
        "datasets": datasets,
    }
    out = ROOT / "training_code" / "data_manifest.json"
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{out}: {len(bases)} base models, {len(trained)} trained models, {len(datasets)} data files")


if __name__ == "__main__":
    main()
