"""Reproducible read-only model audit. Writes only into its output directory."""
import argparse
import collections
import contextlib
import io
import json
import math
import re
import sys
import time
import traceback
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.decision import DecisionController
from app.evaluation.scorer import evaluate_single_answer
from app.ingestion import get_workspace, strip_accents
from app.output import OutputFormatter
from app.planner import SemanticPlanner, detect_expected_type
from app.temporal import TemporalEngine


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def norm(value):
    text = unicodedata.normalize("NFC", str(value)).casefold()
    return "".join(c for c in text if not c.isspace() and not unicodedata.category(c).startswith("P"))


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def strict_value(pred, target, aliases=None):
    if type(target) is bool:
        return type(pred) is bool and pred == target
    if number(target):
        return number(pred) and math.isclose(pred, target, rel_tol=0, abs_tol=1e-6)
    if isinstance(target, str):
        accepted = [target]
        def collect(item):
            if isinstance(item, list):
                for child in item:
                    collect(child)
            elif isinstance(item, str):
                accepted.append(item)
        collect(aliases or [])
        return isinstance(pred, str) and norm(pred) in {norm(a) for a in accepted}
    if isinstance(target, list):
        return isinstance(pred, list) and len(pred) == len(target) and all(
            strict_value(p, t, aliases[i] if isinstance(aliases, list) and i < len(aliases) else None)
            for i, (p, t) in enumerate(zip(pred, target)))
    return pred == target


def strict_score(pred, gt):
    """Rulebook-based audit proxy, not the organizer's unpublished scorer."""
    if pred.get("type") == "abstain":
        return "abstain"
    if pred.get("type") != gt["type"]:
        return "incorrect"
    if "reason" in pred and not isinstance(pred["reason"], str):
        return "incorrect"
    typ = gt["type"]
    p, t = pred.get("answer"), gt.get("answer")
    if typ == "unanswerable":
        return "correct"
    if typ == "table":
        if not isinstance(p, dict) or set(p) != {"columns", "rows"}:
            return "incorrect"
        pc, tc = p["columns"], t["columns"]
        if not isinstance(pc, list) or not all(isinstance(c, str) for c in pc) or len(pc) != len(tc) or len(set(pc)) != len(pc):
            return "incorrect"
        if not isinstance(p["rows"], list) or len(p["rows"]) != len(t["rows"]):
            return "incorrect"
        order = [pc.index(c) for c in tc] if set(pc) == set(tc) else list(range(len(tc)))
        remaining = list(t["rows"])
        for row in p["rows"]:
            if not isinstance(row, list) or len(row) != len(pc):
                return "incorrect"
            reordered = [row[i] for i in order]
            match = next((i for i, tr in enumerate(remaining) if strict_value(reordered, tr)), None)
            if match is None:
                return "incorrect"
            remaining.pop(match)
        return "correct"
    if typ == "date":
        ok = isinstance(p, str) and p == t
    else:
        ok = strict_value(p, t, gt.get("alias"))
    return "correct" if ok else "incorrect"


def summary(rows, key="strict_status"):
    counts = collections.Counter(r[key] for r in rows)
    n = len(rows)
    c, w, a = (counts[k] for k in ("correct", "incorrect", "abstain"))
    return dict(total=n, correct=c, incorrect=w, abstain=a, PA=(c-w)/n if n else 0,
                coverage=(c+w)/n if n else 0, accuracy=c/(c+w) if c+w else 0)


def grouped(rows, key):
    groups = collections.defaultdict(list)
    for row in rows:
        groups[str(row[key])].append(row)
    return {k: summary(v) for k, v in sorted(groups.items())}


def category(question):
    q = strip_accents(question)
    rules = [
        ("debt", ["con_no", "cong_no", "tra_no", "thu_no", "no_qua", "tuoi_no", "ghi_no", "tra_gop"]),
        ("inventory_expiry", ["ton_kho", "con_ton", "het_han", "han_dung", "het_hang", "lo_hang", "con_hang", "trong_kho"]),
        ("purchase", ["nhap", "nha_cung_cap"]),
        ("profit_cost", ["lai", "loi", "gia_von", "chi_phi"]),
        ("comparison", ["so_voi", "tang_truong", "chenh", "cung_ky", "bao_nhieu_%", "thay_doi"]),
        ("ranking", ["nhat", "top", "xep_hang"]),
        ("revenue", ["doanh_thu", "bao_nhieu_tien", "bao_nhiu_tien", "ban_duoc"]),
    ]
    return next((name for name, words in rules if any(w in q for w in words)), "other")


def execute(q, planner, is_test=False, ws=None):
    start = time.perf_counter()
    error = None
    try:
        ws = ws or get_workspace(q["business_id"], is_test)
        typ, val, conf, reason = planner.plan_and_execute(q["question"], q["as_of_date"], ws)
        pred = DecisionController().decide(q["id"], typ, val, conf, reason)
        raw = OutputFormatter.format(q["id"], typ, val, reason)
    except Exception:
        error = traceback.format_exc()
        typ, val, conf, reason = "abstain", None, 0, error.splitlines()[-1]
        pred = raw = {"id": q["id"], "type": "abstain"}
    return dict(**q, prediction=pred, raw_prediction=raw, raw_type=typ, confidence=conf,
                reason=reason, error=error, expected_type=detect_expected_type(q["question"]),
                category=category(q["question"]), elapsed_seconds=time.perf_counter()-start)


def benchmark(out, split, planner, filename=None):
    questions = read_jsonl(ROOT / split / "questions.jsonl")
    gt_path = ROOT / split / "answers.jsonl"
    gts = {g["id"]: g for g in read_jsonl(gt_path)} if gt_path.exists() else {}
    rows = []
    with (out / (filename or f"{split}_details.jsonl")).open("w", encoding="utf-8") as fp:
        for i, q in enumerate(questions):
            row = execute(q, planner, split == "public_test")
            if gts:
                gt = gts[q["id"]]
                row.update(ground_truth=gt, target_type=gt["type"],
                           strict_status=strict_score(row["prediction"], gt),
                           local_status=evaluate_single_answer(row["prediction"], gt)[1])
            else:
                row.update(target_type="unlabeled", strict_status="unlabeled", local_status="unlabeled")
            fp.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            fp.flush()
            rows.append(row)
            if (i+1) % 250 == 0 or i+1 == len(questions):
                print(f"{split}: {i+1}/{len(questions)}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="result/deep_audit_20261028")
    parser.add_argument("--public", action="store_true")
    args = parser.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    planner = SemanticPlanner(TemporalEngine(str(ROOT / "train/calendar.csv")))
    rows = benchmark(out, "train", planner)
    result = dict(mode="rules_only_production_decision_controller", strict=summary(rows),
                  local=summary(rows, "local_status"), by_type=grouped(rows, "target_type"),
                  by_business=grouped(rows, "business_id"), by_category=grouped(rows, "category"),
                  by_confidence=grouped(rows, "confidence"),
                  exceptions=sum(bool(r["error"]) for r in rows),
                  scorer_disagreements=sum(r["strict_status"] != r["local_status"] for r in rows))
    threshold_rows = []
    for threshold in [0, .6, .65, .7, .8, .82, .85, .9, .91, .95, .98, .99, 1]:
        reclassified = []
        for row in rows:
            p = row["raw_prediction"] if row["confidence"] >= threshold else {"type": "abstain"}
            reclassified.append({"strict_status": strict_score(p, row["ground_truth"])})
        threshold_rows.append(dict(threshold=threshold, **summary(reclassified)))
    result["global_threshold_diagnostic_train_only"] = threshold_rows
    latencies = sorted(r["elapsed_seconds"] for r in rows)
    result["latency"] = {f"p{p}": latencies[min(len(latencies)-1, int(len(latencies)*p/100))] for p in [50,90,95,99]}
    result["latency"]["total_seconds"] = sum(latencies)
    (out / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    if args.public:
        public_planner = SemanticPlanner(TemporalEngine(str(ROOT / "public_test/calendar.csv")))
        public = benchmark(out, "public_test", public_planner)
        psummary = dict(total=len(public), prediction_types=dict(collections.Counter(r["prediction"]["type"] for r in public)),
                        exceptions=sum(bool(r["error"]) for r in public))
        (out / "public_summary.json").write_text(json.dumps(psummary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
