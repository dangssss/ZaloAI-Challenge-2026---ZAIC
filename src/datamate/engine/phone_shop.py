"""Phone-shop questions (rulebook §6 "Cửa hàng điện thoại"), read from the question's words.

The parser has no measure for trade-ins, what the customer pays, phones by model
line or warranty visits, so a phone shop's question naming one of them is answered
here. A shop counts as a phone shop when its item types include new and used phones
("máy mới", "máy cũ"); only orders neither cancelled nor returned count (§1).

* Trade-in: the money of the used phones taken from customers, deducted from their
  orders, by the order's day. It does not lower revenue.
* What the customer pays: the order's lines, minus its discount, minus the trade-in.
* Phones: lines of new or used phones (accessories excluded), counted in units.
* Model line: the item name before its capacity ("…GB"); brand: the first word
  ("iPhone" is Apple).
* Warranty rate of a period: warranty visits received in the period over phones sold
  in it; a phone sold in a period "brought to warranty" has a visit by its IMEI up to
  the day asked.
"""

from __future__ import annotations

import re
from typing import Any, Optional

import pandas as pd

from datamate.engine_core.ingestion import parse_numeric, strip_accents
from datamate.engine.order_books import asked_period
from datamate.engine.plan_context import PlanError, build_sales_context, model_line, product_key, resolve_period
from datamate.question.normalizer import fold

PHONE_KINDS = ("may moi", "may cu")
IMEI = re.compile(r"\d{14,16}")


def _money(value: Any) -> float:
    if value is None or (isinstance(value, float) and pd.isna(value)) or str(value).strip() == "":
        return 0.0
    return float(parse_numeric(value))


def _described(readme: Any, frame: pd.DataFrame, pattern: str) -> Optional[str]:
    for section in getattr(readme, "sections", None) or []:
        for header, description in section.columns.items():
            if strip_accents(header) in frame and re.search(pattern, description.lower()):
                return strip_accents(header)
    return None


def _brand(name: str) -> str:
    first = product_key(name).split(" ")[0] if name else ""
    return "apple" if first == "iphone" else first


def _named_model_line(text: str, phones: pd.DataFrame) -> Optional[str]:
    """The shop's model line the question names, the longest one ("iphone 13 pro max" over
    "iphone 13"); a name followed by a further model word ("iphone 13 pro" when the shop has
    no such line) names none."""
    for line in sorted(set(phones["product_key"].map(model_line)) - {""}, key=len, reverse=True):
        found = re.search(rf"(?<![a-z0-9]){re.escape(line)}(?![a-z0-9])(?!\s+(?:pro|max|plus|ultra|mini|fe|5g|\d))", text)
        if found:
            return line
    return None


def _orders(ws: Any, readme: Any, lines: pd.DataFrame) -> pd.DataFrame:
    """Valid orders: day, goods, discount, trade-in, what the customer pays."""
    sales = ws.tables["sales"]
    ids = sales["_order_id"].astype(str).str.strip()
    valid = lines[lines["order_valid"]]
    orders = valid.groupby("order_id").agg(day=("day", "first"), goods=("amount", "sum"))
    discount = _described(readme, sales, r"bớt|giảm giá của (?:cả )?đơn") or next(
        (c for c in sales.columns if re.search(r"^bot$|^giam_gia_(?:hd|don)$|^tien_giam$", str(c))), None)
    orders["discount"] = (sales[discount].map(_money).groupby(ids).first().reindex(orders.index).fillna(0.0)
                          if discount else 0.0)
    trade_in = _described(readme, sales, r"thu máy cũ") or next(
        (c for c in sales.columns if re.search(r"^thu_may_cu$|^tien_thu_may", str(c))), None)
    if trade_in:
        orders["trade_in"] = sales[trade_in].map(_money).groupby(ids).first().reindex(orders.index).fillna(0.0)
    else:
        orders["trade_in"] = 0.0
        for table in ws.tables.values():
            price = next((c for c in table.columns if re.search(r"^gia_thu", str(c))), None)
            ref = next((c for c in table.columns if re.search(r"^tru_vao|so_ban$", str(c))), None)
            if price and ref:
                key = lambda v: re.sub(r"\.0+$", "", str(v).strip())
                amounts = table.groupby(table[ref].map(key))[price].apply(lambda s: s.map(_money).sum())
                orders["trade_in"] = orders.index.map(lambda i: amounts.get(key(i), 0.0))
                break
    orders["pays"] = orders["goods"] - orders["discount"] - orders["trade_in"]
    return orders


def _warranty(ws: Any) -> Optional[pd.DataFrame]:
    for table in ws.tables.values():
        received = next((c for c in table.columns if re.search(r"^ngay_nhan", str(c))), None)
        imei = next((c for c in table.columns if re.search(r"^imei", str(c))), None)
        model = next((c for c in table.columns if re.search(r"^may$|^dong_may", str(c))), None)
        if received and imei:
            return pd.DataFrame({"day": pd.to_datetime(table[received], errors="coerce").dt.strftime("%Y-%m-%d"),
                                 "imei": table[imei].astype(str).str.replace(r"\.0$", "", regex=True).str.strip(),
                                 "model": table[model].astype(str).str.strip() if model else ""}).dropna(subset=["day"])
    return None


def phone_answer(question: str, as_of: str, ws: Any, readme: Any, engine: Any) -> Optional[tuple[str, Any]]:
    """(answer type, value) for a phone-shop question these rules cover, or None."""
    context = build_sales_context(ws)
    lines = context.lines
    kinds = lines["category"].map(lambda c: fold(str(c)).strip())
    if not kinds.isin(PHONE_KINDS).any():
        return None
    text = fold(question)
    # "Máy bán ra tháng 8, tới hôm nay ...": "tới hôm nay" names the day of the count, not the period
    period = asked_period(question, as_of, engine)
    if period is None:
        try:
            period = resolve_period(engine, question, as_of)
        except Exception:  # noqa: BLE001
            return None
    within = lines[lines["order_valid"] & (lines["day"] >= period.start) & (lines["day"] <= period.end)]
    phones = within[within["category"].map(lambda c: fold(str(c)).strip()).isin(PHONE_KINDS)]
    asks_count = re.search(r"\b(?:may|bao nhieu|bn|bnhiu|so)\b", text)
    if re.search(r"\bthu (?:lai |mua )?may cu\b|\bmay cu thu\b|\btien may cu\b", text):
        orders = _orders(ws, readme, lines)
        orders = orders[(orders["day"] >= period.start) & (orders["day"] <= period.end)]
        if re.search(r"\bkhach phai tra\b|\btru (?:tien )?bot\b", text):
            pass  # "khách trả thêm bao nhiêu khi đã trừ máy cũ và giảm giá": the payment rule below
        elif re.search(r"\bchiem\b|%|\bphan tram\b|\bti le\b", text) and re.search(r"\bdon\b", text):
            return "percent", round((orders["trade_in"] > 0).mean() * 100 + 1e-9, 2) if len(orders) else None
        else:
            return "number", int(orders["trade_in"].sum() + 0.5)
    if re.search(r"\bkhach phai tra\b|\bphai tra\b.*\bkhach\b", text):
        orders = _orders(ws, readme, lines)
        orders = orders[(orders["day"] >= period.start) & (orders["day"] <= period.end)]
        if orders.empty:
            return None
        if re.search(r"\b(?:binh quan|trung binh)\b", text):
            return "number", int(orders["pays"].sum() / len(orders) + 0.5)
        return "number", int(orders["pays"].sum() + 0.5)
    if re.search(r"\bbao hanh\b", text):
        visits = _warranty(ws)
        if visits is None:
            return None
        in_period = visits[(visits["day"] >= period.start) & (visits["day"] <= period.end)]
        if re.search(r"\bdong may\b", text) and re.search(r"\bnhieu nhat\b|\bnhat\b", text):
            counts = in_period.groupby(in_period["model"]).size()
            return ("string", sorted(counts.index, key=lambda m: (-counts[m], m))[0]) if len(counts) else None
        if re.search(r"\bso voi\b|\bchiem\b|%|\bti le\b", text):
            sold = phones["qty"].sum()
            return ("percent", round(len(in_period) / sold * 100 + 1e-9, 2)) if sold else None
        if re.search(r"\bban\b.*\b(?:mang (?:toi|lai)|da duoc|it nhat)\b", text):
            sold_on: dict[str, str] = {}
            sales = ws.tables["sales"]
            imei_column = next((c for c in sales.columns if re.search(r"^imei", str(c))), None)
            if imei_column is None:
                return None
            day = sales["_order_date"].astype(str).str[:10]
            valid = (sales["_is_valid_order"].astype(bool) & (day >= period.start) & (day <= period.end)
                     & sales["_category"].map(lambda c: fold(str(c)).strip()).isin(PHONE_KINDS))
            for cell, sold_day in zip(sales.loc[valid, imei_column], day[valid]):
                if pd.isna(cell):
                    continue
                for imei in IMEI.findall(str(cell).replace(" ", "")):
                    sold_on[imei] = min(sold_on.get(imei, sold_day), sold_day)
            # a visit before the sale was the previous owner's (a used phone sold again)
            upto = visits[visits["day"] <= as_of]
            back = {imei for imei, visit_day in zip(upto["imei"], upto["day"])
                    if imei in sold_on and visit_day >= sold_on[imei]}
            return "number", len(back)
        if asks_count:
            return "number", int(len(in_period))
        return None
    named = _named_model_line(text, lines[lines["category"].map(lambda c: fold(str(c)).strip()).isin(PHONE_KINDS)])
    if named and asks_count and not re.search(r"\btien\b|\bdthu\b|\bdoanh thu\b|%|\bchiem\b|\bnao\b", text):
        # "iPhone 13 bán được mấy chiếc": every capacity and colour of the line, new and used
        of_line = phones[phones["product_key"].map(model_line) == named]
        kind = of_line["category"].map(lambda c: fold(str(c)).strip())
        if re.search(r"\bcu\b", text) and not re.search(r"\bmoi\b", text):
            of_line = of_line[kind == "may cu"]
        elif re.search(r"\bmoi\b", text) and not re.search(r"\bcu\b", text):
            of_line = of_line[kind == "may moi"]
        return "number", int(of_line["qty"].sum())
    if re.search(r"\bdong may\b", text) and re.search(r"\bnhieu\b|\btop\b|\bchay\b", text):
        counts = phones.groupby(phones["product_key"].map(model_line))["qty"].sum()
        shown = phones["product"].map(lambda p: re.split(r"\s\d+\s?(?:GB|gb|TB|tb)", " ".join(str(p).split()))[0])
        lines_of = phones["product_key"].map(model_line)
        # the spelling most lines use ("iPhone 16", not the one "IPHONE 16" line)
        display = shown.groupby(lines_of).agg(lambda s: s.value_counts().index[0]).to_dict()
        ordered = sorted(counts.index, key=lambda k: (-counts[k], k))
        k = re.search(r"\b(\d+)\s+dong may\b", text)
        return "list", [display[key] for key in ordered[:int(k.group(1)) if k else 3]]
    if re.search(r"\bchiem\b|%|\bphan tram\b", text):
        if re.search(r"\bmay moi\b", text) and re.search(r"\btien\b|\bdthu\b|\bdoanh thu\b", text):
            total = phones["amount"].sum()
            new = phones[phones["category"].map(lambda c: fold(str(c)).strip()) == "may moi"]["amount"].sum()
            return ("percent", round(new / total * 100 + 1e-9, 2)) if total else None
        brand = next((b for b in phones["product"].map(_brand).unique() if b and re.search(rf"\b{b}\b", text)), None)
        if brand and re.search(r"\b(?:so may|may ban|tong so may)\b", text):
            total = phones["qty"].sum()
            share = phones[phones["product"].map(_brand) == brand]["qty"].sum()
            return ("percent", round(share / total * 100 + 1e-9, 2)) if total else None
    if re.search(r"\b(?:trung binh|binh quan)\b.*\b(?:may|chiec)\b", text) and re.search(r"\btien\b|\bgia\b", text):
        qty = phones["qty"].sum()
        return ("number", int(phones["amount"].sum() / qty + 0.5)) if qty else None
    if re.search(r"\btien\b|\bdthu\b|\bdoanh thu\b|\bnao\b", text):
        return None  # money of a group, or "which item": the parser's measures
    if asks_count and re.search(r"\b(?:may|chiec|dien thoai)\b", text) and \
            re.search(r"\bphu kien\b|\bdien thoai\b|\bmay cu\b|\bmay moi\b", text):
        used = re.search(r"\b(?:may|dien thoai) cu\b", text) and not re.search(r"\bmay moi\b", text)
        new = re.search(r"\bmay moi\b", text) and not re.search(r"\bmay cu\b", text)
        kind = phones["category"].map(lambda c: fold(str(c)).strip())
        chosen = phones[kind == "may cu"] if used else phones[kind == "may moi"] if new else phones
        return "number", int(chosen["qty"].sum())
    return None
