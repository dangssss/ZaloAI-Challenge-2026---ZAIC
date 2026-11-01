"""P0 answers whose kind contradicts what the question asks are withheld.

app.planner picks its branch by keywords, so a few words with two meanings send a
question to the wrong branch. Three contradictions are checked; each one caught only
wrong answers on train and withheld no right one:

  order_status   the answer counts cancelled / returned orders, but the question has
                 no word about order status ("đơn trả bằng chuyển khoản" is about how
                 the order was paid, not a returned order);
  two_values     the question asks two values ("lần lượt", "bên nào", two "bao nhiêu"),
                 the answer is one number;
  stock_change   the question asks purchases minus sales ("số nhập trừ số bán"), the
                 answer comes from a branch that never reads purchases.

A withheld answer becomes abstain, so the question goes to the LLM.
"""

from __future__ import annotations

import re
from typing import Optional

from demo_lab.question.normalizer import fold_tokens

STATUS_REASON = re.compile(r"cancel|return|refund|\bhuy\b|tra hang", re.IGNORECASE)
STATUS_WORDS = re.compile(r"\b(huy|hoan|tra hang|tra lai|doi tra|bom|that bai|khong thanh concg|tra ve)\b")
TWO_VALUES = re.compile(r"\blan luot\b|\bben nao\b|\bmoi ben\b|\bhai so\b|\b2 so\b|bao nhieu.*\b(va|con)\b.*bao nhieu|bao nhieu.*,.*bao nhieu|doanh thu .* va doanh thu|dthu .* va dthu|so don .* va so don|moi loai (bao nhieu|bn|bnhiu|nhiu)")
STOCK_CHANGE = re.compile(r"\bnhap\b.*\btru\b.*\bban\b|\bban\b.*\btru\b.*\bnhap\b")
STOCK_IN_WAREHOUSE = re.compile(r"\b(ton kho|nam trong kho|trong kho|ton cuoi|luu kho)\b")
DEBT_WORDS = re.compile(r"\b(cong no|khoan no|tuoi no|khach tra no|thu hoi.*no|no qua.*ngay|con no bn|con no bao nhieu)\b")
PRESCRIPTION_WORDS = re.compile(r"\b(ke don|khong ke don|hok ke don|hong ke don|khong can don|don bac si)\b")
TOTAL_REVENUE_REASON = re.compile(r"total revenue|planner e5", re.IGNORECASE)
SEQUENCE_WORDS = re.compile(r"3 thang|tung thang|moi thang|lan luot theo thu tu|theo thu tu do")
PRODUCT_RANKING_REASON = re.compile(r"product ranking|planner d2", re.IGNORECASE)
EXPIRY_WORDS = re.compile(r"het han|han dung|lo thuoc|lo hang")
PURCHASE_REASON = re.compile(r"purchase|nhap|nhập|import", re.IGNORECASE)
SCALAR_TYPES = ("number", "percent")


def contradiction(question: str, answer_type: Optional[str], reason: Optional[str]) -> Optional[str]:
    """Why the P0 answer does not answer the question, or None when nothing contradicts it."""
    if answer_type in (None, "abstain", "unanswerable"):
        return None
    words = " ".join(fold_tokens(question))
    reason_str = reason or ""
    reason_fold = " ".join(fold_tokens(reason_str))
    if STATUS_REASON.search(reason_str) and not STATUS_WORDS.search(words):
        return "order_status"
    if answer_type in SCALAR_TYPES and TWO_VALUES.search(words):
        return "two_values"
    if STOCK_CHANGE.search(words) and not PURCHASE_REASON.search(reason_str):
        return "stock_change"
    if STOCK_IN_WAREHOUSE.search(words) and re.search(r"revenue|doanh thu|order count", reason_str, re.IGNORECASE):
        return "stock_vs_revenue"
    if DEBT_WORDS.search(words) and TOTAL_REVENUE_REASON.search(reason_str):
        return "debt_vs_revenue"
    if PRESCRIPTION_WORDS.search(words) and TOTAL_REVENUE_REASON.search(reason_str):
        return "prescription_vs_total_revenue"
    if SEQUENCE_WORDS.search(words) and PRODUCT_RANKING_REASON.search(reason_str):
        return "sequence_vs_ranking"
    if answer_type == "list" and PRODUCT_RANKING_REASON.search(reason_str) and any(w in words for w in ["ban ra bao nhieu", "may cai", "so luong", "ton cuoi"]):
        return "scalar_quantity_vs_ranking"
    if EXPIRY_WORDS.search(words) and re.search(r"product ranking|planner d2|customer ranking|planner d1", reason_str, re.IGNORECASE):
        return "expiry_vs_ranking"
    if re.search(r"nhom than thiet|khach nhom|nhom khach", words) and re.search(r"category share", reason_str, re.IGNORECASE):
        return "customer_group_vs_category_share"
    if answer_type == "list" and PRODUCT_RANKING_REASON.search(reason_str) and re.search(r"\b(bao nhieu|may)\s+(cai|chiec|hop|goi|ly|lon|noi|cuc|chai|don)\b|\bban (?:duoc|dc|ra)\s+(?:tong cong\s+)?(?:bao nhieu|bn|may)\b", words):
        return "scalar_quantity_vs_ranking"
    if re.search(r"nhom hang|danh muc|loai hang|nhom mat mui|nhom vitamin|nhom tieu hoa", words) and TOTAL_REVENUE_REASON.search(reason_str):
        return "category_vs_total_revenue"
    if re.search(r"\b(bao nhieu|may)\s+(noi|lon|ly|chai|hop|goi)\b", words) and TOTAL_REVENUE_REASON.search(reason_str):
        return "unit_quantity_vs_total_revenue"
    if answer_type in SCALAR_TYPES:
        if re.search(r"lai gop|loi nhuan gop|lai rong|loi nhuan", words) and TOTAL_REVENUE_REASON.search(reason_str):
            return "profit_vs_total_revenue"
        if re.search(r"ca sang|ca chieu|ca toi", words) and TOTAL_REVENUE_REASON.search(reason_str):
            return "shift_vs_total_revenue"
        if re.search(r"dien thoai|zalo|kenh|tai quay", words) and TOTAL_REVENUE_REASON.search(reason_str):
            return "channel_vs_total_revenue"
        if re.search(r"doanh thu tuan trc cua cua hang|doanh thu tuan truoc cua cua hang", words) and TOTAL_REVENUE_REASON.search(reason_str):
            return "invalid_total_revenue"
    if re.search(r"dien thoai|zalo|kenh|tai quay", words) and PRODUCT_RANKING_REASON.search(reason_str):
        return "channel_vs_ranking"
    if re.search(r"ai la khach|khach hang nao|khach nao", words) and re.search(r"so luong don|order count", reason_str, re.IGNORECASE):
        return "customer_vs_order_count"
    if re.search(r"het hang\b", words) and (re.search(r"het han|lo het han", reason_str, re.IGNORECASE) or re.search(r"het han|lo het han", reason_fold)):
        return "stock_vs_expiry"
    if re.search(r"don gia|gia ban|gia bao nhieu", words) and re.search(r"sold weight / count", reason_str, re.IGNORECASE):
        return "price_vs_count"
    if reason_str == "Unit quantity sold":
        return "unfiltered_unit_quantity"
    if re.search(r"van dang ban|con kinh doanh|dang ban", words) and "E3.45 Unsold products" in reason_str:
        return "active_products_unsold"
    return None
