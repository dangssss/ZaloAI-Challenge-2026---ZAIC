"""Build a leakage-aware, executable Text-to-Plan dataset for Colab.

The old round-2 generator selected the first retrieved table and labelled many
purchase questions as ``sales``.  This generator chooses a semantic table,
records the aggregation contract, and splits by business_id before writing any
training file.  It never invents a numeric answer for the language model.
"""
import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from app.ingestion import get_workspace, strip_accents
from app.planner import detect_expected_type
from app.schema_resolver import LitESchemaResolver
from app.temporal import TemporalEngine


def read_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def choose_table(ws, question):
    q = strip_accents(question.lower())
    names = list(ws.tables)
    def candidates(words):
        return [n for n in names if any(w in strip_accents(n).lower() for w in words)]
    if any(k in q for k in ["nhap", "phieu_nhap", "mua_hang", "nha_cung_cap"]):
        found = candidates(["nhap", "mua_hang", "phieunhap"])
        if found:
            return found[0]
    if any(k in q for k in ["ton_kho", "het_han", "han_dung", "lo_hang"]):
        found = candidates(["ton", "lohang", "han"])
        if found:
            return found[0]
    if any(k in q for k in ["cong_no", "con_no", "tra_no", "tuoi_no"]):
        found = candidates(["congno", "sono", "tragop"])
        if found:
            return found[0]
    if "sales" in ws.tables:
        return "sales"
    return names[0] if names else None


def aggregation(question, expected_type):
    q = strip_accents(question.lower())
    if expected_type == "date":
        return "argmax_date", "date"
    if expected_type == "percent":
        return "ratio_percent", "numeric"
    if expected_type == "boolean":
        return "boolean_predicate", "boolean"
    if expected_type == "table":
        return "group_table", "table"
    if expected_type == "list":
        return "rank_list", "list"
    if any(k in q for k in ["bao_nhieu don", "bao_nhieu_don", "so don", "may don", "dem so don"]):
        return "count_distinct_order", "number"
    if any(k in q for k in ["bao nhieu khach", "bao_nhieu_khach", "may khach"]):
        return "count_distinct_customer", "number"
    if any(k in q for k in ["trung binh", "binh quan"]):
        return "average", "number"
    if any(k in q for k in ["nhat", "top", "xep hang"]):
        return "rank", expected_type
    return "sum", "number"


def build(output_dir, val_ratio=0.2, seed=20261028):
    random.seed(seed)
    questions = read_jsonl(ROOT / "train/questions.jsonl")
    answers = {x["id"]: x for x in read_jsonl(ROOT / "train/answers.jsonl")}
    calendar = TemporalEngine(str(ROOT / "train/calendar.csv"))
    workspaces, resolvers = {}, {}
    businesses = sorted({q["business_id"] for q in questions})
    random.shuffle(businesses)
    n_val = max(1, round(len(businesses) * val_ratio))
    val_businesses = set(businesses[:n_val])
    train, val, diagnostics = [], [], {"train_businesses": sorted(set(businesses)-val_businesses), "val_businesses": sorted(val_businesses), "purchase_target_tables": {}, "skipped": 0, "skipped_unresolved_target": 0}
    for q in questions:
        gt = answers.get(q["id"])
        if not gt:
            diagnostics["skipped"] += 1
            continue
        biz = q["business_id"]
        if biz not in workspaces:
            workspaces[biz] = get_workspace(biz, False)
            resolvers[biz] = LitESchemaResolver(workspaces[biz])
        ws = workspaces[biz]
        expected = gt.get("type") or detect_expected_type(q["question"])
        scope = calendar.resolve(q["question"], q["as_of_date"])
        target = choose_table(ws, q["question"])
        agg, value_type = aggregation(q["question"], expected)
        is_unanswerable = expected == "unanswerable"
        q_norm = strip_accents(q["question"].lower())
        is_purchase = any(k in q_norm for k in ["nhap", "phieu_nhap", "mua_hang", "nha_cung_cap"])
        # Never teach a purchase question to use the generic sales table.  If
        # the package has no identifiable purchase ledger, keep it out of the
        # planner SFT set and let the symbolic unanswerable/schema guard handle
        # it at inference time.
        if is_purchase and not is_unanswerable and (target is None or target == "sales"):
            diagnostics["skipped_unresolved_target"] += 1
            continue
        plan = {
            "intent": "unanswerable" if is_unanswerable else agg,
            "expected_type": expected,
            "target_table": None if is_unanswerable else target,
            "aggregation": None if is_unanswerable else agg,
            "time_filter": {"start_date": scope.start_date, "end_date": scope.end_date,
                            "prev_start_date": scope.prev_start_date, "prev_end_date": scope.prev_end_date},
            "valid_order_policy": "exclude_cancelled_and_returned",
            "unit_policy": "base_unit",
            "is_unanswerable": is_unanswerable,
        }
        prompt = (f"Doanh nghiệp: {biz}\nNgày tham chiếu (as_of_date): {q['as_of_date']}\n"
                  f"Các bảng liên quan: {list(ws.tables)}\n"
                  f"Schema liên quan: {json.dumps(resolvers[biz].retrieve_relevant_schema(q['question'], top_k_tables=6), ensure_ascii=False)}\n"
                  f"Câu hỏi: {q['question']}")
        sample = {"messages": [
            {"role": "system", "content": "Bạn là bộ phân tích DataMate. Chỉ trả về JSON plan đúng schema; không tự đoán số. Nếu dữ liệu không đủ, dùng is_unanswerable=true."},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": json.dumps(plan, ensure_ascii=False)},
        ]}
        (val if biz in val_businesses else train).append(sample)
        if is_purchase:
            diagnostics["purchase_target_tables"][target or "NONE"] = diagnostics["purchase_target_tables"].get(target or "NONE", 0) + 1
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, data in [("train.jsonl", train), ("validation.jsonl", val)]:
        with (out / name).open("w", encoding="utf-8") as f:
            for row in data:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    diagnostics.update(train_samples=len(train), validation_samples=len(val), total_businesses=len(businesses), seed=seed)
    (out / "manifest.json").write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(diagnostics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default=str(ROOT / "upload_for_training" / "verified_plan_split"))
    p.add_argument("--val-ratio", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=20261028)
    args = p.parse_args()
    build(args.output_dir, args.val_ratio, args.seed)
