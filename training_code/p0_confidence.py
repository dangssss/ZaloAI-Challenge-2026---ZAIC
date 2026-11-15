"""Learn the per-question confidence of trusted P0 answers (src/datamate/guard/p0_confidence.py).

Input: run folders of P0 on train-shop sets (run_pipeline.py --split train --policy p0_only
--micro-llm, with the canon server), each holding trace.jsonl. Only answers whose solver
signature the trust table trusts are used, which are the ones P0 gives alone. The label is
whether P0's answer was right.

The words each solver signature met in right answers (p0_signature_words.json) come from the
same answers. For an answer of one shop they are counted over the other shops only, as a new
shop would meet them.

The probabilities are checked out of fold, one shop held out at a time, so a shop's own
names and wordings never vouch for it. The model is then fitted on all of them and written
with the threshold:

    python training_code/p0_confidence.py RUN_DIR [RUN_DIR ...] --threshold 0.8 --write
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from datamate.evaluation.scoring import score_answer  # noqa: E402
from datamate.guard.p0_confidence import MET_SHOPS, WORDS_PATH, Confidence, features, question_vocab, words  # noqa: E402
from datamate.guard.router import TRUST_MIN, TrustTable, signature  # noqa: E402
from datamate.solvers.intent import unread  # noqa: E402

L2 = 1.0  # ridge on the standardized weights


def trusted(run_dirs: list[Path]) -> list[tuple[str, dict]]:
    """(set, trace row) of every answer P0 gives alone."""
    out = []
    for run_dir in run_dirs:
        for line in (run_dir / "trace.jsonl").open(encoding="utf-8"):
            row = json.loads(line)
            p0, precision = row.get("p0") or {}, (row.get("route") or {}).get("p0_precision")
            if p0.get("type") not in (None, "abstain") and precision is not None and precision >= TRUST_MIN:
                row["key"] = signature(row.get("p0_reason"), p0.get("type"))
                row["right"] = score_answer(p0, row["truth"])[1] == "correct"
                out.append((run_dir.name, row))
    return out


def met_by(answers: list[tuple[str, dict]]) -> dict[str, dict[str, set[str]]]:
    """signature -> word -> shops whose right answers of that signature used it."""
    seen: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for _, row in answers:
        if row["right"]:
            for word in set(words(row.get("normalized") or "")):
                seen[row["key"]][word].add(row["business_id"])
    return seen


def rows(answers: list[tuple[str, dict]], seen: dict[str, dict[str, set[str]]]) -> list[dict]:
    trust, vocab, out = TrustTable.load(), question_vocab(), []
    for name, row in answers:
        p0, key, shop = row["p0"], row["key"], row["business_id"]
        read = row.get("read") or {}
        met = (lambda word, key=key, shop=shop: len(seen[key][word] - {shop}) >= MET_SHOPS)
        feats = features(row["question"], row.get("normalized") or "", read.get("changes", []),
                         read.get("unknown", []), row.get("p0_reason"), p0.get("type"),
                         row["route"]["p0_precision"], trust.table[key].answered if key in trust.table else 0,
                         bool((row.get("time") or {}).get("start")), vocab, met)
        # flagged already: a qualifier P0 did not read, a word nothing read, canon's rewrite over P0
        flagged = bool(unread(row.get("normalized") or "", row.get("p0_reason")) or read.get("unknown")
                       or "canonicalized over" in str(row.get("p0_reason") or ""))
        out.append({"set": name, "shop": shop, "feats": feats, "flagged": flagged, "right": row["right"]})
    return out


def fit(x: np.ndarray, y: np.ndarray, weight: np.ndarray) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Weighted ridge logistic regression by Newton steps; (weights, bias, mean, scale)."""
    mean, scale = x.mean(0), x.std(0)
    scale[scale == 0] = 1.0
    z = np.hstack([np.ones((len(x), 1)), (x - mean) / scale])
    beta = np.zeros(z.shape[1])
    ridge = np.eye(z.shape[1]) * L2
    ridge[0, 0] = 0.0
    for _ in range(50):
        p = 1 / (1 + np.exp(-z @ beta))
        grad = z.T @ (weight * (p - y)) + ridge @ beta
        hess = (z * (weight * p * (1 - p))[:, None]).T @ z + ridge
        step = np.linalg.solve(hess, grad)
        beta -= step
        if np.abs(step).max() < 1e-8:
            break
    return beta[1:], float(beta[0]), mean, scale


def predict(x: np.ndarray, w: np.ndarray, b: float, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-(b + ((x - mean) / scale) @ w)))


def auc(p: np.ndarray, y: np.ndarray) -> float:
    pos, neg = p[y == 1], p[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("runs", nargs="+", type=Path)
    args.add_argument("--threshold", type=float, default=0.8)
    args.add_argument("--write", action="store_true", help="fit on everything and write the model")
    options = args.parse_args()
    answers = trusted(options.runs)
    seen = met_by(answers)
    data = rows(answers, seen)
    names = list(data[0]["feats"])
    x = np.array([[r["feats"][n] for n in names] for r in data])
    y = np.array([r["right"] for r in data], dtype=float)
    shops = np.array([r["shop"] for r in data])
    sets = np.array([r["set"] for r in data])
    already = np.array([r["flagged"] for r in data])
    # every set counts as much as its wrong answers say: a big clean set does not drown the noisy ones
    weight = np.ones(len(y))
    oof = np.zeros(len(y))
    for shop in sorted(set(shops)):
        held = shops == shop
        w, b, m, s = fit(x[~held], y[~held], weight[~held])
        oof[held] = predict(x[held], w, b, m, s)
    print(f"{len(y)} trusted P0 answers, {int((1 - y).sum())} wrong; out-of-shop AUC {auc(oof, y):.3f}")
    for run in sorted(set(sets)):
        at = sets == run
        print(f"  {run}: {at.sum()} answers, {int((1 - y[at]).sum())} wrong, AUC {auc(oof[at], y[at]):.3f}")
    print(f"already flagged: {int((already & (y == 0)).sum())} wrong / {int((already & (y == 1)).sum())} right; "
          f"AUC on the rest {auc(oof[~already], y[~already]):.3f}")
    print("threshold: newly flagged (wrong / right) per set")
    for t in (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97):
        flagged = (oof < t) & ~already
        parts = [f"{run[-16:]} {int((flagged & (sets == run) & (y == 0)).sum())}/{int((flagged & (sets == run) & (y == 1)).sum())}"
                 for run in sorted(set(sets))]
        print(f"  {t:.2f}: all {int((flagged & (y == 0)).sum())}/{int((flagged & (y == 1)).sum())} | " + " | ".join(parts))
    w, b, m, s = fit(x, y, weight)
    print("weights:", ", ".join(f"{n} {v:+.2f}" for n, v in sorted(zip(names, w), key=lambda nv: -abs(nv[1]))))
    if options.write:
        met = {key: sorted(word for word, shops in by_word.items() if len(shops) >= MET_SHOPS)
               for key, by_word in sorted(seen.items())}
        WORDS_PATH.write_text(json.dumps({k: v for k, v in met.items() if v}, ensure_ascii=False), encoding="utf-8")
        model = Confidence(names, m.tolist(), s.tolist(), w.tolist(), b, options.threshold)
        model.save(answers=len(y), wrong=int((1 - y).sum()), auc_out_of_shop=round(auc(oof, y), 4),
                   runs=[p.name for p in options.runs])
        print("written", options.threshold)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
