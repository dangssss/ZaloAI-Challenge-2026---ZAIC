"""Solver for purchase minus sales questions (stock change in period).

Rulebook §1, §2, §5:
- "lấy số nhập trừ số bán của Bánh croissant trong tháng 10/2025 thì được bao nhiêu cái?"
- "lay so nhap tru so ban cua salonpas cao dan hop 24 goi x 10 mieng trong thang 1/2026 thi dc bnhiu goi"
- "Tháng 3/2025, số nhập trừ số bán của Telfast HD 180mg hộp 3 vỉ x 10 viên là bao nhiêu viên?"
- "Chênh lệch nhập trừ bán của Smecta hộp 30 gói trong tháng 4 năm 2026 là bao nhiêu gói?"
"""

from __future__ import annotations

import re
from typing import Any, Optional

from datamate.ingest.canonical_views import get_canonical_views, name_key
from datamate.engine.plan_context import resolve_period
from datamate.question.normalizer import fold
from datamate.solvers.rounding import quantity

CONFIDENCE = 0.95
Result = tuple[str, Any, float, Optional[str]]

STOCK_CHANGE_PATTERN = re.compile(
    r"\bnhap\b.*\btru\b.*\bban\b|"
    r"\bban\b.*\btru\b.*\bnhap\b|"
    r"\bchenh lech nhap tru ban\b|"
    r"\blay so nhap tru so ban\b|"
    r"\bso nhap tru so ban\b"
)


def _q(text: str) -> str:
    return re.sub(r"\s+", " ", fold(text))


def solve_stock_change(question: str, as_of_date: str, ws: Any, temporal_engine: Any) -> Optional[Result]:
    q = _q(question)
    if not STOCK_CHANGE_PATTERN.search(q):
        return None

    try:
        cv = get_canonical_views(ws)
        p_df = cv.views.get("purchase")
        s_df = ws.tables.get("sales")
        if p_df is None or s_df is None or p_df.empty or s_df.empty:
            return None

        period = resolve_period(temporal_engine, question, as_of_date)
        if period is None:
            return None

        # Find best matching product in purchase catalog
        p_names = [p for p in p_df["product"].dropna().unique() if str(p).strip()]
        matched_product = None
        best_score = 0
        q_fold = fold(question)

        for name in p_names:
            nf = fold(str(name))
            tokens = [t for t in nf.split() if len(t) > 2]
            if not tokens:
                continue
            matching_tokens = sum(1 for t in tokens if t in q_fold)
            score = matching_tokens / len(tokens)
            if score > best_score and matching_tokens >= 2:
                best_score = score
                matched_product = name

        if not matched_product or best_score < 0.4:
            return None
        # Packs ("hộp 3 vỉ x 10 viên") need the unit the question asks for. Quantities are in
        # base units, so they answer only a question that asks that unit ("số viên nhập trừ số
        # viên bán"); a pack asked in another unit is left to the rulebook engine.
        if re.search(r"\d+\s*(?:goi|vien|mieng|vi|ong|chai|tuyp)\b", fold(str(matched_product))):
            asked = re.search(r"\b(?:so|tong)\s+(\w+)\s+nhap\b|\b(?:bao nhieu|bnhiu|bn|may)\s+(\w+)\s*\??\s*$", _q(question))
            base = fold(str(cv.base_units.get(name_key(matched_product)) or "")).strip()
            if not asked or not base or (asked.group(1) or asked.group(2)) != base:
                return None

        # Filter purchase in period (ensure date-only comparison)
        p_sub = p_df[
            (p_df["product"] == matched_product)
            & (p_df["receipt_date"].astype(str).str[:10] >= period.start)
            & (p_df["receipt_date"].astype(str).str[:10] <= period.end)
            & ~p_df["is_cancelled"]
        ]
        p_qty = float(p_sub["base_qty"].sum()) if not p_sub.empty else 0.0

        # Filter sales in period (ensure date-only comparison)
        p_fold_matched = fold(matched_product)
        s_sub = s_df[
            (s_df["_product"].astype(str).map(fold) == p_fold_matched)
            & (s_df["_order_date"].astype(str).str[:10] >= period.start)
            & (s_df["_order_date"].astype(str).str[:10] <= period.end)
            & (s_df["_is_valid_order"] == True)
        ]
        s_qty = float(s_sub["_base_qty"].sum()) if not s_sub.empty else 0.0

        diff = quantity((p_qty - s_qty))
        return "number", diff, CONFIDENCE, f"§1/§2/§5 purchase số nhập trừ số bán {matched_product}"
    except Exception:
        return None
