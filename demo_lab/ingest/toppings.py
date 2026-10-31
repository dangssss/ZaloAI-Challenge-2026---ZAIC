"""Toppings written in the same cell as the drink are two items (rulebook rule on toppings).

Some shops write "Trà sữa + Topping Trân châu đen" or "Trà sữa (thêm trân châu đen)" on
one sales line. The rule counts the topping and the main item as two separate items,
so such a line becomes two lines: the main item and one line per topping.

A part of the cell is a topping when it says "topping" or when its name, without the
word "topping", is a topping the shop also sells on its own line ("Topping Trân châu
đen" sold alone makes "trân châu đen" a topping). A cell is split only when exactly one
part is not a topping, so a combo name ("Combo A + B") is left as it is.

Money: a topping line takes the topping's usual price (the median unit price of its own
lines) times its quantity; the main item keeps the rest of the line amount. A topping
with no usual price gets its quantity but no money (that money stays with the main
item); the order total is unchanged either way.
"""

from __future__ import annotations

import re
from typing import Any, Optional

import pandas as pd

from demo_lab.question.normalizer import fold_tokens

# Accented words only: "kem" is also the topping "Kem cheese".
SEPARATORS = re.compile(r"\s*(?:\+|,|;|\(|\)|\bkèm\b|\bthêm\b|\bvới\b|&)\s*", re.IGNORECASE)
TOPPING_WORD = re.compile(r"^(?:topping|tp)\b\.?\s*", re.IGNORECASE)
COUNT = re.compile(r"^(?:x\s*)?(\d+)\s*(?:x\s+)?|\s+x\s*(\d+)$", re.IGNORECASE)


def _key(name: Any) -> str:
    return " ".join(fold_tokens(TOPPING_WORD.sub("", str(name).strip())))


def known_toppings(sales: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Toppings sold on their own lines: key -> display name, usual unit price, unit."""
    own = sales[sales["_product"].fillna("").astype(str).str.strip().str.match(TOPPING_WORD)]
    found: dict[str, dict[str, Any]] = {}
    for name, rows in own.groupby(own["_product"].astype(str).str.strip()):
        qty = pd.to_numeric(rows["_qty"], errors="coerce")
        amount = pd.to_numeric(rows["_amount"], errors="coerce")
        unit_price = (amount / qty).where(qty > 0)
        found[_key(name)] = {"name": name, "price": float(unit_price.median()) if unit_price.notna().any() else None,
                             "unit": rows["_unit"].dropna().astype(str).mode().iloc[0] if "_unit" in rows and rows["_unit"].notna().any() else None}
    return found


def split_cell(cell: str, toppings: dict[str, dict[str, Any]]) -> Optional[tuple[str, list[tuple[str, int]]]]:
    """(main item, [(topping name, count), ...]) for a cell holding a drink and its toppings, else None."""
    parts = [p.strip() for p in SEPARATORS.split(cell) if p and p.strip()]
    if len(parts) < 2 or _is_topping(parts[0], toppings):
        return None  # the cell must start with the drink: "Topping Trân châu (đen)" is one topping
    found = []
    for part in parts[1:]:
        count, text = 1, part
        match = COUNT.search(text)
        if match:
            count = int(match.group(1) or match.group(2))
            text = COUNT.sub("", text).strip()
        if not _is_topping(text, toppings):
            return None  # "Combo A + B": not a drink with toppings
        found.append((toppings.get(_key(text), {}).get("name", text), count))
    return parts[0], found


def _is_topping(text: str, toppings: dict[str, dict[str, Any]]) -> bool:
    key = _key(text)
    return bool(key) and (bool(TOPPING_WORD.match(text.strip())) or key in toppings)


def split_toppings(sales: pd.DataFrame) -> pd.DataFrame:
    """The sales lines with every drink-plus-topping cell split into separate lines."""
    if sales is None or sales.empty or "_product" not in sales:
        return sales
    candidates = sales["_product"].astype(str).str.contains(SEPARATORS, regex=True, na=False)
    if not candidates.any():
        return sales
    toppings = known_toppings(sales)
    rows: list[dict[str, Any]] = []
    changed = False
    for index, row in sales.iterrows():
        split = split_cell(str(row["_product"]), toppings) if candidates.loc[index] else None
        if split is None:
            rows.append(row.to_dict())
            continue
        changed = True
        main, found = split
        qty = pd.to_numeric(row.get("_qty"), errors="coerce")
        qty = 1.0 if pd.isna(qty) else float(qty)
        amount = pd.to_numeric(row.get("_amount"), errors="coerce")
        lines = []
        for name, count in found:
            info = toppings.get(_key(name), {})
            price = info.get("price")
            lines.append({**row.to_dict(), "_product": name, "_qty": qty * count, "_base_qty": qty * count,
                          "_unit": info.get("unit") or row.get("_unit"), "_cost": None,
                          "_price": price, "_amount": price * qty * count if price is not None else None})
        for line in lines:
            if line["_amount"] is None:  # no usual price: its money stays with the drink
                line["_amount"] = 0.0
        topping_money = sum(line["_amount"] for line in lines)
        if pd.notna(amount) and topping_money <= float(amount):
            main_amount = float(amount) - topping_money
        else:  # the usual prices do not fit this line: the whole amount stays with the drink
            main_amount = amount
            for line in lines:
                line["_amount"], line["_price"] = 0.0, None
        main_line = {**row.to_dict(), "_product": main, "_amount": main_amount}
        if pd.notna(main_amount) and qty:
            main_line["_price"] = float(main_amount) / qty
        rows.append(main_line)
        rows.extend(lines)
    return pd.DataFrame(rows, columns=sales.columns) if changed else sales
