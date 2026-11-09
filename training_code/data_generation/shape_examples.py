"""Verified parser examples for QuerySpec shapes the model rarely writes, on train-split shops.

The parser's examples and LoRA data come from train questions it already answers; shapes
P0 answers on train never get a verified spec, and the model writes them wrong on unseen
shops ("which supplier was paid the most" as a value with a made-up filter, "bought minus
sold" as the quantity sold). This script writes such questions for the
train-split shops with the spec that answers them:

  supplier_amount   nhà cung cấp nhập nhiều tiền nhất      argmax purchase_amount by supplier
  main_supplier     nhà cung cấp chính (nhiều phiếu nhất)  argmax purchase_receipt_count by supplier
  stock_change      số nhập trừ số bán của một món          difference purchase_quantity - quantity
  top_customer      khách nào mua nhiều đơn nhất            argmax order_count by customer (one name)
  group_item        nhóm X thì món nào thu nhiều tiền nhất  argmax revenue by product, category filter
  group_quantity    nhóm X bán được bao nhiêu ly            quantity in the base unit, category filter
  group_unit_item   nhóm X món nào bán nhiều kg nhất        argmax quantity by product, category filter

group_item alone taught the parser that "nhóm X ... món nào / bao nhiêu" means money: a LoRA
trained on it answered "how many cups did group X sell" with the revenue.
The two unit families keep the group questions on both measures.

A spec is kept only when the engine's answer equals the answer computed here from the
shop's views by the rulebook's definition; ties are skipped. Validation and internal_test
shops are never used.

    python training_code/data_generation/shape_examples.py                       # write .cache/datamate_lab/shapes/examples.jsonl
    python training_code/data_generation/shape_examples.py --store               # also add them to resources/spec_examples.jsonl
    python training_code/data_generation/shape_examples.py --finetune <data.jsonl>   # LoRA data: that file re-rendered + these
    python training_code/data_generation/shape_examples.py --split validation        # held-out questions to measure the parser
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any, Callable, Optional

ROOT = Path(__file__).resolve().parents[2]
for _path in (ROOT / "src", ROOT / "training_code"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import pandas as pd  # noqa: E402

from datamate.engine_core.temporal import TemporalEngine  # noqa: E402
from datamate.engine.plan_context import customer_display, product_key  # noqa: E402
from datamate.engine.query_engine import execute_spec  # noqa: E402
from datamate.evaluation.scoring import score_answer  # noqa: E402
from datamate.ingest.semantic_layer import get_layer  # noqa: E402
from datamate.ingest.workspace import get_lab_workspace  # noqa: E402
from datamate.llm.examples import EXAMPLES_PATH  # noqa: E402
from datamate.llm.query_parser import layer_tables  # noqa: E402
from datamate.llm.query_spec import parse_spec  # noqa: E402
from datamate.paths import RUNS_DIR, TRAIN_DIR  # noqa: E402
from datamate.question.normalizer import normalize_question, shop_vocabulary  # noqa: E402
from datamate.runlog import logged_run  # noqa: E402
from data_generation.synth_questions import Shop, best, chat, month_span, month_text, number, splits  # noqa: E402

OUT = RUNS_DIR / "shapes" / "examples.jsonl"
PER_FAMILY = 3  # questions per family and shop
# few shops record suppliers or purchases: more questions each, other wordings and months
PER_FAMILY_OF = {"supplier_amount": 8, "main_supplier": 8, "stock_change": 5}
# Few-shot examples only for the shapes the parser got wrong on held-out shops (0/20 nhập trừ
# bán, 3/8 nhà cung cấp chính, 6/8 nhà cung cấp nhiều tiền nhất); "khách nào mua nhiều đơn
# nhất" and "nhóm X món nào" were already right, and their many shared words crowded the
# examples other questions need.
STORED = ("supplier_amount", "main_supplier", "stock_change")
# the period as the normalizer leaves it ("th3/2025" -> "tháng 3/2025"); the spec copies it
PERIOD = re.compile(r"(?:tháng|thang) \d{1,2}(?:/\d{2,4}| (?:năm|nam) \d{4})?|(?<![\d/])\d{1,2}/\d{4}(?![\d/])"
                    r"|(?:tháng|thang) (?:trước|truoc|rồi|roi)", re.IGNORECASE)

Family = Callable[[Shop, Any, random.Random, date], Optional[tuple[str, dict[str, Any], dict[str, Any]]]]
FAMILIES: dict[str, Family] = {}


def family(name: str):
    def register(fn: Family) -> Family:
        FAMILIES[name] = fn
        return fn
    return register


def _month(shop: Shop, rng: random.Random, today: date) -> Optional[tuple[str, date, date]]:
    months = shop.months(today)
    if not months:
        return None
    y, m = rng.choice(months[-14:])
    a, b = month_span(y, m)
    return month_text(y, m, rng, today), a, b


def _purchases(shop: Shop, a: date, b: date) -> Optional[pd.DataFrame]:
    purchase = shop.ctx.views.views.get("purchase")
    if purchase is None or not {"receipt_date", "supplier"} <= set(purchase.columns):
        return None
    rows = purchase[(purchase["receipt_date"] >= a.isoformat()) & (purchase["receipt_date"] <= b.isoformat())
                    & ~purchase["is_cancelled"]]
    return rows[rows["supplier"].fillna("").astype(str).str.strip() != ""]


def _period_spec(when: str) -> list[dict[str, str]]:
    return [{"text": when}]


@family("supplier_amount")
def _supplier_amount(shop, ws, rng, today):
    found = _month(shop, rng, today)
    if found is None:
        return None
    when, a, b = found
    rows = _purchases(shop, a, b)
    if rows is None or rows.empty or "line_amount" not in rows or rows["line_amount"].isna().any():
        return None
    key = best(rows.groupby("supplier")["line_amount"].sum())
    if key is None:
        return None
    text = rng.choice([f"{when} nhập hàng của nhà cung cấp nào nhiều tiền nhất?", f"{when} tiền nhập hàng từ ncc nào cao nhất?",
                       f"Nhà cung cấp nào được tiệm nhập nhiều tiền nhất {when}?", f"{when} shop nhập của ncc nào lớn nhất?"])
    spec = {"answer_type": "string", "operation": "argmax", "source": "purchase_lines",
            "measure": {"metric": "purchase_amount"}, "periods": _period_spec(when), "group_by": "supplier"}
    return text, spec, {"type": "string", "answer": str(key)}


@family("main_supplier")
def _main_supplier(shop, ws, rng, today):
    found = _month(shop, rng, today)
    if found is None:
        return None
    when, a, b = found
    rows = _purchases(shop, a, b)
    if rows is None or rows.empty or "receipt_id" not in rows:
        return None
    key = best(rows.drop_duplicates("receipt_id").groupby("supplier")["receipt_id"].nunique())
    if key is None:
        return None
    text = rng.choice([f"{when}, nhà cung cấp chính của cửa hàng là ai?", f"{when} ncc nào giao hàng cho tiệm nhiều phiếu nhất?",
                       f"Nhà cung cấp chính {when} là ai?"])
    spec = {"answer_type": "string", "operation": "argmax", "source": "purchase_lines",
            "measure": {"metric": "purchase_receipt_count"}, "periods": _period_spec(when), "group_by": "supplier"}
    return text, spec, {"type": "string", "answer": str(key)}


@family("stock_change")
def _stock_change(shop, ws, rng, today):
    found = _month(shop, rng, today)
    if found is None:
        return None
    when, a, b = found
    purchase = shop.ctx.views.views.get("purchase")
    if purchase is None or not {"receipt_date", "base_qty", "product"} <= set(purchase.columns):
        return None
    rows = purchase[(purchase["receipt_date"] >= a.isoformat()) & (purchase["receipt_date"] <= b.isoformat())
                    & ~purchase["is_cancelled"]]
    rows = rows[rows["product"].notna()]
    if rows.empty:
        return None
    name = rng.choice(sorted(set(rows["product"].astype(str))))
    key = product_key(name)
    bought = rows[rows["product"].map(product_key) == key]["base_qty"].sum()
    sold = shop.goods(a, b)
    sold = sold[sold["product_key"] == key]["base_qty"].sum()
    unit = shop.base_unit.get(key) or ""
    spoken = next((u for u in shop.lines["unit"].unique() if u and product_key(u) == product_key(unit)), unit)
    unit_words = f" {spoken}" if spoken else ""
    text = rng.choice([f"{when}, số nhập trừ số bán của {name} là bao nhiêu{unit_words}?",
                       f"Lấy số nhập trừ số bán của {name} trong {when} thì được bao nhiêu?",
                       f"Chênh lệch nhập trừ bán của {name} {when} là bao nhiêu{unit_words}?",
                       f"{when} {name} nhập về trừ số bán ra thì còn chênh bao nhiêu?"])
    spec = {"answer_type": "number", "operation": "difference", "source": "order_lines",
            "measure": {"metric": "purchase_quantity"}, "periods": _period_spec(when),
            "filters": [{"column": "product", "value": name}], "compare": {"kind": "other_measure", "measure": "quantity"}}
    return text, spec, {"type": "number", "answer": number(bought - sold)}


@family("top_customer")
def _top_customer(shop, ws, rng, today):
    if not shop.has_customers():
        return None
    found = _month(shop, rng, today)
    if found is None:
        return None
    when, a, b = found
    lines = shop.window(a, b)
    lines = lines[lines["customer_key"].fillna("").astype(str).str.strip() != ""]
    key = best(lines.groupby("customer_key")["order_id"].nunique())
    if key is None:
        return None
    display, aliases = shop.customer(key)
    text = rng.choice([f"{when} khách nào mua nhiều đơn nhất?", f"Khách nào đặt nhiều đơn nhất {when}?",
                       f"{when} ai là khách mua nhiều đơn nhất?"])
    spec = {"answer_type": "string", "operation": "argmax", "source": "order_lines",
            "measure": {"metric": "order_count"}, "periods": _period_spec(when), "group_by": "customer_key"}
    return text, spec, {"type": "string", "answer": display, "alias": aliases}


@family("group_item")
def _group_item(shop, ws, rng, today):
    found = _month(shop, rng, today)
    if found is None:
        return None
    when, a, b = found
    goods = shop.goods(a, b)
    goods = goods[goods["category"].fillna("").astype(str).str.strip() != ""]
    if goods.empty:
        return None
    group = rng.choice(sorted(set(goods["category"].astype(str))))
    key = best(goods[goods["category"].astype(str) == group].groupby("product_key")["amount"].sum())
    if key is None:
        return None
    text = rng.choice([f"{when}, nhóm {group} thì mặt hàng nào thu về nhiều tiền nhất?",
                       f"Trong nhóm {group}, {when} món nào bán được nhiều tiền nhất?",
                       f"{when} nhóm {group} có mặt hàng nào doanh thu cao nhất?"])
    spec = {"answer_type": "string", "operation": "argmax", "source": "order_lines", "measure": {"metric": "revenue"},
            "periods": _period_spec(when), "group_by": "product", "filters": [{"column": "category", "value": group}]}
    return text, spec, {"type": "string", "answer": shop.name(key), "alias": shop.item_alias(key)}


def _group_in_one_unit(shop: Shop, rng: random.Random, today: date):
    """A month, a group whose items all share one base unit, its lines and the unit as the shop writes it."""
    found = _month(shop, rng, today)
    if found is None:
        return None
    when, a, b = found
    goods = shop.goods(a, b)
    goods = goods[goods["category"].fillna("").astype(str).str.strip() != ""]
    groups = []
    for group, lines in goods.groupby(goods["category"].astype(str)):
        units = {shop.base_unit.get(k) for k in lines["product_key"].unique()}
        if len(units) == 1 and None not in units and "" not in units:
            groups.append((group, lines, units.pop()))
    if not groups:
        return None
    group, lines, unit = rng.choice(sorted(groups, key=lambda g: g[0]))
    spoken = next((u for u in shop.lines["unit"].unique() if u and product_key(u) == product_key(unit)), unit)
    return when, group, lines, spoken


@family("group_quantity")
def _group_quantity(shop, ws, rng, today):
    found = _group_in_one_unit(shop, rng, today)
    if found is None:
        return None
    when, group, lines, unit = found
    text = rng.choice([f"{when} nhóm {group} bán được bao nhiêu {unit}?",
                       f"Trong {when}, các mặt hàng nhóm {group} bán ra tổng cộng bao nhiêu {unit}?",
                       f"Nhóm {group} {when} bán ra mấy {unit}?"])
    spec = {"answer_type": "number", "operation": "value", "source": "order_lines", "measure": {"metric": "quantity"},
            "periods": _period_spec(when), "filters": [{"column": "category", "value": group}],
            "params": {"base_unit": unit}}
    return text, spec, {"type": "number", "answer": number(lines["base_qty"].sum())}


@family("group_unit_item")
def _group_unit_item(shop, ws, rng, today):
    found = _group_in_one_unit(shop, rng, today)
    if found is None:
        return None
    when, group, lines, unit = found
    key = best(lines.groupby("product_key")["base_qty"].sum())
    if key is None:
        return None
    text = rng.choice([f"{when}, nhóm {group} có mặt hàng nào bán được nhiều {unit} nhất?",
                       f"Trong nhóm {group}, {when} món nào bán nhiều {unit} nhất?",
                       f"{when} nhóm {group} thì mặt hàng nào bán ra nhiều {unit} nhất?"])
    spec = {"answer_type": "string", "operation": "argmax", "source": "order_lines", "measure": {"metric": "quantity"},
            "periods": _period_spec(when), "group_by": "product", "filters": [{"column": "category", "value": group}]}
    return text, spec, {"type": "string", "answer": shop.name(key), "alias": shop.item_alias(key)}


def _checked(shop: Shop, ws: Any, engine: TemporalEngine, text: str, spec: dict[str, Any], truth: dict[str, Any],
             today: date) -> Optional[dict[str, Any]]:
    """The example when the normalised question still holds the copied words and the spec's answer is the truth."""
    normalized = normalize_question(text, protected=shop_vocabulary(ws)).text
    period = PERIOD.search(normalized)
    if period is None:
        return None
    spec = {**spec, "periods": [{"text": period.group(0)}]}
    copied = [f["value"] for f in spec.get("filters", [])]
    if any(str(value) not in normalized for value in copied):
        return None
    question = {"id": "shape", "business_id": shop.id, "question": normalized, "as_of_date": today.isoformat()}
    parsed, errors = parse_spec(spec, layer_tables(get_layer(ws)))
    if parsed is None or errors:
        return None
    try:
        prediction, _ = execute_spec(question, parsed, ws, engine)
    except Exception:  # noqa: BLE001
        return None
    if score_answer(prediction, {**truth, "id": "shape"})[1] != "correct":
        return None
    return {"business_id": shop.id, "question": normalized, "as_of_date": today.isoformat(), "spec": spec,
            "answer": truth}


def generate(seed: int, split: str = "train") -> list[dict[str, Any]]:
    engine = TemporalEngine(str(TRAIN_DIR / "calendar.csv"))
    rows = []
    for shop_id in splits()[split]:
        shop, ws = Shop(shop_id), get_lab_workspace(shop_id, is_test=False)
        today = shop.end
        for name, fn in FAMILIES.items():
            rng, kept, tries = random.Random(f"{seed}-{shop_id}-{name}"), 0, 0
            seen = set()
            wanted = PER_FAMILY_OF.get(name, PER_FAMILY)
            while kept < wanted and tries < 4 * wanted:
                tries += 1
                made = fn(shop, ws, rng, today)
                if made is None:
                    continue
                text, spec, truth = made
                text = chat(text, rng, marks=rng.random() < 0.6)
                example = _checked(shop, ws, engine, text, spec, truth, today)
                if example is None or example["question"] in seen:
                    continue
                seen.add(example["question"])
                rows.append({**example, "family": name, "id": f"shape-{shop_id}-{name}-{kept}"})
                kept += 1
        print(shop_id, sum(r["business_id"] == shop_id for r in rows), flush=True)
    return rows


def store(rows: list[dict[str, Any]], families: tuple[str, ...] = STORED) -> int:
    """Add the examples of `families` to the parser's example file (resources/spec_examples.jsonl), once each."""
    lines = EXAMPLES_PATH.read_text(encoding="utf-8").splitlines()
    known = {json.loads(line)["question"] for line in lines if line.strip()}
    new = [{"business_id": r["business_id"], "question": r["question"], "spec": r["spec"]}
           for r in rows if r["question"] not in known and r["family"] in families]
    with EXAMPLES_PATH.open("a", encoding="utf-8") as handle:
        for item in new:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    return len(new)


def finetune_data(rows: list[dict[str, Any]], base: Path) -> Path:
    """`base` re-rendered with the current prompt, plus these examples, in a new finetune folder."""
    from datamate.llm.examples import ExampleStore
    from datamate.llm.finetune import Rescuer, reply
    from datamate.llm.query_parser import QueryParser
    from datamate.llm.rulebook import load_rules
    from data_generation.rejection_sample_rft import rebuild

    output = RUNS_DIR / f"finetune-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}" / "data.jsonl"
    rebuild(base, output)
    parser = QueryParser(None, load_rules(str(TRAIN_DIR / "rulebook.md")), ExampleStore.load())
    rescuer = Rescuer(parser, str(TRAIN_DIR / "calendar.csv"), TRAIN_DIR / "data")
    with output.open("a", encoding="utf-8") as handle:
        for row in rows:
            messages = rescuer.messages({"business_id": row["business_id"], "as_of_date": row["as_of_date"]}, row["question"])[0]
            handle.write(json.dumps({"id": row["id"], "business_id": row["business_id"], "source": f"shape_{row['family']}",
                                     "messages": messages, "reply": reply(row["spec"]), "spec": row["spec"]},
                                    ensure_ascii=False) + "\n")
    summary_path = output.parent / "data_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary.update({"shapes": len(rows), "examples": summary.get("examples", 0) + len(rows)})
    summary_path.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return output


@logged_run("shape_examples")
def main() -> None:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--seed", type=int, default=20261106)
    args.add_argument("--store", action="store_true", help="add the examples to resources/spec_examples.jsonl")
    args.add_argument("--finetune", type=Path, default=None, help="LoRA data file to extend with these examples")
    args.add_argument("--split", default="train", choices=["train", "validation", "internal_test"],
                      help="held-out splits only measure: they are never stored or trained on")
    options = args.parse_args()
    if options.split != "train" and (options.store or options.finetune):
        raise SystemExit("held-out shops never become examples")
    rows = generate(options.seed, options.split)
    out = OUT if options.split == "train" else OUT.with_name(f"{options.split}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    by_family = {name: sum(r["family"] == name for r in rows) for name in FAMILIES}
    print(json.dumps(by_family), "->", out)
    if options.store:
        print("added to the parser's examples:", store(rows))
    if options.finetune:
        print("LoRA data ->", finetune_data(rows, options.finetune))


if __name__ == "__main__":
    main()
