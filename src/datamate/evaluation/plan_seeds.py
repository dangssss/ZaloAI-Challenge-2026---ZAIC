"""Hand-written query plans for a random sample of 30 train questions.

Purpose: check that the plan spec (datamate/engine/query_plan.py) can express real questions,
and give an LLM parser few-shot examples. Spans are written as they read after
datamate/question/normalizer.py. Train plans are not "verified" until the executor
reproduces the train answer. Sample: random.seed(101) over train.
"""

from __future__ import annotations

ANSWERABLE = {"answerable": True}


def P(measure, operation, answer_type, periods=(), **extra):
    plan = {**ANSWERABLE, "measure": measure, "operation": operation, "answer_type": answer_type,
            "periods": [{"text": p} for p in periods]}
    plan.update(extra)
    return plan


def F(field, value, negate=False):
    item = {"field": field, "value": value}
    if negate:
        item["negate"] = True
    return item


SEEDS: list[dict] = [
    # ---- train (random.seed(101)) ----
    {"id": "q_cb717b3a7e7c", "plan": P("avg_order_value", "value", "number", ["tháng 6/2025"], filters=[F("customer_group", "thân thiết")])},
    {"id": "q_438bfe9d843a", "plan": P("revenue", "argmax", "date", ["thang 3/2026"], group_by="day")},
    {"id": "q_ba298d899d0e", "plan": P("order_presence", "count_groups", "number", ["Tháng 4/2025"], group_by="product", having={"op": ">=", "value": 231})},
    {"id": "q_7f3deaf5a67d", "plan": P("revenue", "value", "number", ["bữa qua"])},
    {"id": "q_a3c4c02107ee", "plan": P("cancel_rate", "value", "percent", ["Tháng này"])},
    {"id": "q_1039f11f81d8", "plan": P("order_count", "value", "number", ["quý 1 năm 2026"])},
    {"id": "q_e735d1d1fa90", "plan": P("revenue", "value", "number", ["tuần rồi"], filters=[F("shift", "afternoon")])},
    {"id": "q_ae8cac0f4316", "plan": P("revenue", "argmax", "string", ["thang 2 nam 2025"], group_by="customer")},
    {"id": "q_4a7753540dbd", "plan": P("avg_import_price", "value", "number", ["tháng 4/2026"], filters=[F("product", "Panadol Extra hộp 15 vỉ x 12 viên")], params={"per_unit": "hộp"})},
    {"id": "q_d2b32a2c57d8", "plan": P("revenue", "value", "number", ["tháng 2/2026"], filters=[F("product", "gas petrolimex 12kg")])},
    {"id": "q_4cecccad0919", "plan": P("price_change_effect", "value", "percent", [], filters=[F("product", "Nuoc ep dua hau (L)")], params={"date": {"text": "25/11/2025"}, "window_days": 14})},
    {"id": "q_63fc164a2376", "plan": P("revenue", "value", "number", ["tháng 6/2025"], filters=[F("category", "dụng cụ y tế")])},
    {"id": "q_a9513a9b89b6", "plan": P("stock_quantity", "list_items", "list", [], group_by="product", filters=[F("expiry_between", "từ 29/08/2026 đến hết 27/12/2026")], having={"op": ">", "value": 0})},
    {"id": "q_f0a9c2c89441", "plan": P("quantity", "value", "number", ["tháng 2/2026"], filters=[F("product", "topping thạch cà phê")])},
    {"id": "q_49d3650e803b", "plan": P("revenue", "value", "number", ["tuan nay"])},
    {"id": "q_73e8e916caa4", "plan": P("avg_order_value", "value", "number", ["tháng 2/2026"])},
    {"id": "q_9acd34278834", "plan": P("revenue", "value", "number", ["thang 7/2025"])},
    {"id": "q_189cb0ae43e6", "plan": P("revenue", "value", "number", ["hôm qua"])},
    {"id": "q_57cfd4ad4045", "plan": P("revenue", "change_pct", "percent", ["Từ đầu tháng này đến hết hôm nay"], compare={"kind": "same_days_previous_month"})},
    {"id": "q_4336aa159e7c", "plan": P("quantity", "value", "number", ["thang 4/2025"], filters=[F("size", "L"), F("unit", "ly")])},
    {"id": "q_3788e66295f3", "plan": P("avg_order_value", "value", "number", ["thang 3/2026"])},
    {"id": "q_1f89d8d8fb78", "plan": P("order_count", "value", "number", ["hôm qua"])},
    {"id": "q_9cbdf3a6ec79", "plan": P("debt_repaid", "value", "number", ["thang nay"])},
    {"id": "q_b99a2910839c", "plan": P("revenue", "value", "number", ["hôm qua"])},
    {"id": "q_8217870b6fa8", "plan": P("gross_profit", "argmax", "string", ["tháng 7/2025"], group_by="product")},
    {"id": "q_42aae0334857", "plan": P("unsold_item_count", "value", "number", ["từ 11/11/2025 đến hết 17/11/2025"])},
    {"id": "q_a54b40273b31", "plan": P("revenue", "change_pct", "percent", ["từ đầu tháng này đến hết hôm nay"], compare={"kind": "same_days_previous_month"})},
    {"id": "q_73343681bcbb", "plan": P("revenue", "value", "number", ["tháng 1/2025"])},
    {"id": "q_524271ac2881", "plan": P("avg_order_value", "value", "number", ["tuan roi"])},
    {"id": "q_e02828e34a34", "plan": P("revenue", "count_groups", "number", ["thang 3/2026"], group_by="day", having={"op": ">=", "value": 5000000})},
]
