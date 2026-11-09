"""Questions on what the parser has no field for: a product list's brand and number / size,
and an order's fee lines. Both are read from the question's words.

* Brand and size ("sữa số 3 của mọi hãng", "tã size L được bao nhiêu % số gói tã",
  "tã một hãng, mọi size cộng lại", "hãng nào bán nhiều hộp sữa số 1 nhất"): the product list
  gives each item its group ("Nhóm"), brand ("Hãng") and number or size ("Số / Size").
  Quantities are in base units (a "thùng" line counts its bịch). A share is over the
  group's quantity in the period. Only questions that sum over brands or sizes, ask a
  share, or ask which brand are answered: a question naming one item is the parser's.
* Fee lines ("Phí ship", "Voucher", "Dùng <n> điểm"), which loading keeps apart from the
  goods lines (`order_fees`): the money of a kind in the period, on orders neither
  cancelled nor returned (§1). Voucher and points are written negative; the amount asked
  is how much they took off.
"""

from __future__ import annotations

import re
from typing import Any, Optional

import pandas as pd

from datamate.engine_core.ingestion import strip_accents
from datamate.engine.plan_context import build_sales_context, product_key, resolve_period
from datamate.question.normalizer import fold

BRAND = r"^hang$|^hang_sx$|^thuong_hieu$|^nhan_hieu$|^hang_san_xuat$"
SIZE = r"^so_size$|^size$|^so_size_|^kich_co$|^co$"
GROUP = r"^nhom$|^nhom_hang$|^loai_hang$|^danh_muc$"
NAME = r"^ten_hang$|^ten_san_pham$|^ten_sp$|^san_pham$"
SUMS = r"\b(?:tat ca|moi|cac) (?:cac )?(?:hang|size|so)\b|\bgop\b|\btinh (?:het|ca|tat ca)\b|\bhang nao\b"
SHARE = r"\bchiem\b|%|\bphan tram\b|\bti le\b"
COUNT = r"\b(?:bao nhieu|bn|bnhiu|may|tong|so)\b"
FEES = {
    "ship": (r"\bphi (?:ship|giao(?: hang)?|van chuyen)\b|\btien ship\b", r"^phi (?:ship|giao)"),
    "points": (r"\b(?:dung|xai|tru|doi) (?:\w+ )?diem\b|\bdiem (?:tru|thanh vien)\b", r"^dung \d+ diem"),
    "voucher": (r"\bvoucher\b", r"^voucher"),
}


def _column(frame: pd.DataFrame, pattern: str, readme_columns: set[str] = frozenset()) -> Optional[str]:
    described = [c for c in frame.columns if c in readme_columns]
    named = [c for c in frame.columns if re.search(pattern, str(c))]
    return (described or named or [None])[0]


def _readme_columns(readme: Any, pattern: str) -> set[str]:
    found = set()
    for section in getattr(readme, "sections", None) or []:
        for header, description in section.columns.items():
            if re.search(pattern, description.strip().lower()):
                found.add(strip_accents(header))
    return found


def _catalog(ws: Any, readme: Any) -> Optional[pd.DataFrame]:
    """product_key, group, brand, size (folded) of a product list that records brand and size."""
    brands = _readme_columns(readme, r"^hãng|^thương hiệu")
    sizes = _readme_columns(readme, r"\bsize\b|^số của")
    for table in ws.tables.values():
        name, brand = _column(table, NAME), _column(table, BRAND, brands)
        size, group = _column(table, SIZE, sizes), _column(table, GROUP)
        if not (name and brand and size and group) or "_order_id" in table:
            continue
        clean = lambda c: table[c].map(lambda v: " ".join(fold(str(v)).split()) if pd.notna(v) else "")
        catalog = pd.DataFrame({"product_key": table[name].map(product_key), "group": clean(group),
                                "brand": clean(brand), "size": clean(size), "brand_shown": table[brand]})
        return catalog.drop_duplicates("product_key")
    return None


def _words(value: str, text: str) -> bool:
    return bool(value) and re.search(rf"(?<![a-z0-9]){re.escape(value)}(?![a-z0-9])", text) is not None


def _attribute_answer(text: str, lines: pd.DataFrame, catalog: pd.DataFrame) -> Optional[tuple[str, Any]]:
    size = next((s for s in sorted(set(catalog["size"]) - {""}, key=len, reverse=True) if _words(s, text)), None)
    brand = next((b for b in sorted(set(catalog["brand"]) - {""}, key=len, reverse=True) if _words(b, text)), None)
    asks_brand = re.search(r"\bhang nao\b", text)
    if not (size or brand) or not (re.search(SUMS, text) or re.search(SHARE, text) or asks_brand):
        return None
    if any(_words(key.replace("_", " "), text) for key in catalog["product_key"] if key):
        return None  # one named item
    # the group the question names, among those holding the brand / size asked
    holding = catalog[(catalog["size"] == size if size else True) & (catalog["brand"] == brand if brand else True)]
    scored = {g: sum(_words(w, text) for w in g.split() if len(w) >= 3) for g in set(holding["group"]) - {""}}
    group = max(scored, key=lambda g: (scored[g], -len(g)), default=None)
    if group is None or scored[group] == 0:
        return None
    of_group = catalog[catalog["group"] == group]
    sold = lines.merge(of_group, on="product_key")
    chosen = sold[(sold["size"] == size if size else True) & (sold["brand"] == brand if brand else True)]
    if asks_brand:
        by_brand = chosen.groupby("brand_shown")["base_qty"].sum()
        by_brand = by_brand[by_brand > 0]
        return ("string", sorted(by_brand.index, key=lambda b: (-by_brand[b], str(b)))[0]) if len(by_brand) else None
    if re.search(SHARE, text):
        if re.search(r"\b(?:doanh thu|dthu|tien|gia tri|loi nhuan|lai)\b", text):
            return None  # a share of money: the parser's measures
        total = sold["base_qty"].sum()
        return ("percent", round(chosen["base_qty"].sum() / total * 100 + 1e-9, 2)) if total else None
    if re.search(COUNT, text):
        return "number", int(chosen["base_qty"].sum() + 0.5)
    return None


def _fee_answer(text: str, fees: pd.DataFrame, sales: pd.DataFrame, start: str, end: str) -> Optional[tuple[str, Any]]:
    kind = next((k for k, (asked, _) in FEES.items() if re.search(asked, text)), None)
    if kind is None or not re.search(r"\btien\b|\btong\b|\bbao nhieu\b|\bbn\b|\bbnhiu\b|\bhet\b", text):
        return None
    if kind == "voucher" and re.search(r"\bdon\b.*\b(?:may|bao nhieu)\b.*\bdon\b|\bso don\b", text):
        return None  # how many orders used one: the parser's count
    days = pd.to_datetime(fees["_order_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    # an order's status is read on its goods lines ("Huỷ" in the note), not on its fee lines
    orders = sales["_order_id"].astype(str).str.strip()
    dropped = set(orders[sales["_is_cancelled"].astype(bool) | sales["_is_returned"].astype(bool)])
    valid = ~fees["_order_id"].astype(str).str.strip().isin(dropped)
    names = fees["_product"].map(lambda v: " ".join(fold(str(v)).split()))
    rows = fees[valid & (days >= start) & (days <= end) & names.str.contains(FEES[kind][1], regex=True)]
    total = pd.to_numeric(rows["_amount"], errors="coerce").fillna(0.0).sum()
    return "number", int(abs(total) + 0.5)


def catalog_answer(question: str, as_of: str, ws: Any, readme: Any, engine: Any) -> Optional[tuple[str, Any]]:
    """(answer type, value) for a brand / size or fee question these rules cover, or None."""
    text = fold(question)
    fees = ws.tables.get("order_fees")
    asks_fee = fees is not None and not fees.empty and any(re.search(a, text) for a, _ in FEES.values())
    catalog = None if asks_fee else _catalog(ws, readme)
    if not asks_fee and catalog is None:
        return None
    try:
        period = resolve_period(engine, question, as_of)
    except Exception:  # noqa: BLE001
        return None
    if asks_fee:
        return _fee_answer(text, fees, ws.tables["sales"], period.start, period.end)
    lines = build_sales_context(ws).lines
    within = lines[lines["order_valid"] & (lines["day"] >= period.start) & (lines["day"] <= period.end)]
    return _attribute_answer(text, within[["product_key", "base_qty"]], catalog)
