"""P0 answers whose kind contradicts what the question asks are withheld.

engine_core.planner picks its branch by keywords, so a few words with two meanings send a
question to the wrong branch. Three contradictions are checked; each one caught only
wrong answers on train and withheld no right one:

  order_status   the answer counts cancelled / returned orders, but the question has
                 no word about order status ("đơn trả bằng chuyển khoản" is about how
                 the order was paid, not a returned order);
  two_values     the question asks two values ("lần lượt", "bên nào", two "bao nhiêu"),
                 the answer is one number;
  stock_change   the question asks purchases minus sales ("số nhập trừ số bán"), the
                 answer comes from a branch that never reads purchases.

A withheld answer becomes abstain, so the question goes to the LLM. hieple241 added
more such rules (stock_vs_revenue, debt_vs_revenue ...).

unread() is softer: it lists the qualifiers a question has and the solver's reason does
not name. The answer is kept, and the pipeline checks it against the LLM's.
"""

from __future__ import annotations

import re
from typing import Optional

from datamate.question.normalizer import fold_tokens

STATUS_REASON = re.compile(r"cancel|return|refund|\bhuy\b|tra hang", re.IGNORECASE)
STATUS_WORDS = re.compile(r"\b(huy|hoan|tra hang|tra lai|doi tra|bom|that bai|khong thanh concg|tra ve)\b")
TWO_VALUES = re.compile(r"\blan luot\b|\bben nao\b|\bmoi ben\b|\bhai so\b|\b2 so\b|bao nhieu.*\b(va|con)\b.*bao nhieu|bao nhieu\b.+\bbao nhieu\b|doanh thu .* va doanh thu|dthu .* va dthu|so don .* va so don|moi loai (bao nhieu|bn|bnhiu|nhiu)")
STOCK_CHANGE = re.compile(r"\bnhap\b.*\btru\b.*\bban\b|\bban\b.*\btru\b.*\bnhap\b")
STOCK_IN_WAREHOUSE = re.compile(r"\b(ton kho|nam trong kho|trong kho|ton cuoi|luu kho)\b")
DEBT_WORDS = re.compile(r"\b(cong no|khoan no|tuoi no|khach tra no|thu hoi.*no|no qua.*ngay|con no bn|con no bao nhieu)\b")
PRESCRIPTION_WORDS = re.compile(r"\b(ke don|khong ke don|hok ke don|hong ke don|khong can don|don bac si)\b")
TOTAL_REVENUE_REASON = re.compile(r"total revenue|planner e5", re.IGNORECASE)
# One value per channel / side / kind asked; the whole-shop total is none of them.
PER_PART = re.compile(r"\b(?:moi|tung) (?:kenh|ben|loai|nhom|phuong thuc|hinh thuc)\b")
AVERAGE_WORDS = re.compile(r"\b(?:trung binh|binh quan|tb)\b")
# "bao nhiêu khách có ít nhất 5 đơn": customers counted by their order count.
COUNTS_CUSTOMERS = re.compile(r"\b(?:bao nhieu|may|bn|bnhiu|so|dem) khach\b")
DELIVERED_SO_FAR = re.compile(r"\b(?:da giao|giao duoc|da cho di|cho di|da cho|xe da giao|da van chuyen)\b")
ORDER_THRESHOLD_REASON = re.compile(r"orders with revenue|so don co (?:tien hang|doanh thu)", re.IGNORECASE)
# "nhóm mắt mũi họng", "nhóm vitamin": a product group the total revenue branch does not
# filter by (it filters customer groups: sỉ, thân thiết, lẻ). It summed the whole shop on train.
PRODUCT_GROUP = re.compile(r"\bnhom (?!khach\b|si\b|le\b|than thiet\b|vip\b|ban si\b)[a-z]")
SEQUENCE_WORDS = re.compile(r"3 thang|tung thang|moi thang|lan luot theo thu tu|theo thu tu do")
PRODUCT_RANKING_REASON = re.compile(r"product ranking|planner d2", re.IGNORECASE)
EXPIRY_WORDS = re.compile(r"het han|han dung|lo thuoc|lo hang")
PURCHASE_REASON = re.compile(r"purchase|nhap|nhập|import", re.IGNORECASE)
SCALAR_TYPES = ("number", "percent")
# The plain order count (every valid order of the window) and what it does not read
ORDER_COUNT_REASON = re.compile(r"order / bill count|^§1/§2 số lượng đơn hàng$", re.IGNORECASE)
COUNT_CONDITION = re.compile(r"ngay phai tra|han (?:tra|thanh toan)|ban chiu|mua chiu|ban thieu|ghi no|\bgiao\b|\bcho\b.*\bdot\b|\bdot\b"
                             r"|tro len|tro xuong|it nhat \d|\btren \d|\bduoi \d|\bdat \d"
                             r"|\bdu \d|\d (?:(?:d|dong|k|nghin|ngan|tr|trieu) )?len\b")  # "tiền hàng đủ 41.000 đồng lên"
COUNTS_PEOPLE = re.compile(r"\b(?:bao nhieu|may|bn|bnhiu|nhieu) nguoi\b")
UNIT_ASKED = re.compile(r"\b(?:bao nhieu|may|bn|bnhiu|nhieu)\s+(?:noi|lon|ly|chai|hop|goi|kg|vi|vien|loc|cay|bo|m|m2|m3|lo|ong|con|phan|dia|to|"
                        r"bich|thung|tuyp|cai|chiec|mieng|bao|cuon|tam|doi|bat|chen|coc|can|set|suat|xe|tan)\b")
COUNT_ASKED = re.compile(r"\b(?:bao nhieu|may|bn|bnhiu|nhieu)\s+(?:don|hoa don|bill|ngay|bua|khach|mat hang|mon|san pham)\b")
AMOUNT_REASON = re.compile(r"\btong\b|\btien\b|doanh thu|revenue")
# A price asked: "đơn giá", "giá bao nhiêu", "giá một ly", "bao nhiêu tiền một hộp"
PRICE_ASKED = re.compile(r"\b(?:don gia|gia ban|gia bao nhieu|gia (?:mot|1)|bao nhieu (?:tien )?(?:mot|1) "
                         r"(?:ly|chai|hop|goi|kg|cai|lon|vi|cay|tui|bich|dia|to|phan|suat|chiec|cuon|m|lit|thung|ong|lo|tuyp|vien|con))\b")
# The branch that sums one item's revenue or quantity sold
SPECIFIC_PRODUCT_REASON = re.compile(r"\bE3\b|specific product", re.IGNORECASE)
# Parts of a question that narrow or reshape its answer. A P0 solver matches a keyword and
# may answer the wider question when one of these is there and its reason does not name it
# ("doanh thu ca chiều tuần trước" answered with the whole week's revenue). On train, 6 of the
# 8 trusted P0 answers the LLM got right had one; 14 % of trusted answers have one.
QUALIFIERS = re.compile(
    r"\bca (?:sang|chieu|toi|trua|dem)\b|\bnhom\b|\bkenh\b|dien thoai|tai quay|zalo|grab|shopee|online|"
    r"\b(?:hang|mon|san pham|mat hang|khach|nha cung cap|ncc) nao\b|\bai\b|\btung\b|\bmoi (?:ben|loai|nguoi)\b|"
    r"\blan luot\b|\bchuyen khoan\b|\btien mat\b|\bcod\b|\bvi dien tu\b|\bhoat chat\b|\bke don\b|"
    r"(?<!doanh )\bthu (?:hai|ba|tu|nam|sau|bay|[2-7])\b|\bchu nhat\b|\bcuoi tuan\b|\bngay thuong\b")  # "doanh thu 3 tháng" is no weekday
# "khách Trần Văn Bình": a named customer. Adding "của khách <name>" to train questions left
# P0's answer unchanged in 376 of 408 probes; weekdays in 415 of 418.
NAMED_CUSTOMER = re.compile(r"\b(?:khách|khach|kh)(?: hàng| hang)?\s+((?:[A-ZĐ][\wÀ-ỹ]*\s*){2,4})")


# "Which item / customer / mechanic ..." asks for a name; "bao nhiêu", "mấy", "%" ask for an amount.
ASKS_ENTITY = re.compile(r"\b(?:mat hang|san pham|mon|hang|khach(?: hang)?|nhan vien|nv|tho|nha cung cap|ncc|nhom|"
                         r"dong may)\b(?:\s+\w+){0,2}?\s+(?:nao|gi)\b|\bai\b|\bla gi\b")
ASKS_AMOUNT = re.compile(r"\b(?:bao nhieu|bnhiu|bn|may|tong|phan tram|ti le|ty le)\b|%")


def unread(question: str, reason: Optional[str]) -> list[str]:
    """Qualifiers the question has and the P0 solver's reason does not name."""
    words, said = " ".join(fold_tokens(question)), " ".join(fold_tokens(reason or ""))
    missed = [found.group(0) for found in QUALIFIERS.finditer(words) if found.group(0) not in said]
    for found in NAMED_CUSTOMER.finditer(question):
        name = " ".join(fold_tokens(found.group(1)))
        if name and name not in said:
            missed.append(f"khach {name}")
    return missed


# Branches that answer for the whole shop: its revenue, order count, average order, the
# months' revenue, its top customers. A question naming one of the shop's items or groups
# asks for a part of that ("tiền bán sơn Maxilite trong nhà 18L tháng 9/2025"), so the
# solver matched the metric and dropped the name.
SHOP_WIDE_REASON = re.compile(
    r"^(?:planner E5\. Total Revenue|planner E0\.1[bc] |planner E1\. Cancelled|planner unlabelled branch|View: tổng tiền phiếu nhập"
    r"|§1 thay đổi revenue|§1/§2 (?:giá trị trung bình một đơn|số lượng đơn h|xu hướng doanh thu|doanh thu các tháng|tháng có doanh thu"
    r"|doanh thu ca|lãi gộp|số đơn có doanh thu|chênh lệch)|§3 (?:top \d+ )?khách mua)")
# Columns of the shop's files that hold a group of items, besides the sales lines' product and category
ITEM_GROUP_COLUMN = re.compile(r"^(?:_category|nhom|nhom_hang|loai_hang|danh_muc|hoat_chat|thuong_hieu|nhan_hieu)$")
# Words this frequent in questions ("đến", "mấy", "trả") are no evidence of a name on their own.
COMMON_QUESTION_WORD = 300


def catalog_names(ws: object) -> list[str]:
    """Names of the shop's items and item groups, cached on the workspace."""
    cached = getattr(ws, "_catalog_names", None)
    if cached is not None:
        return cached
    from datamate.question.entity_linker import product_names
    names = set(product_names(ws))
    for frame in (getattr(ws, "tables", {}) or {}).values():
        for column in getattr(frame, "columns", []):
            if ITEM_GROUP_COLUMN.match(str(column)) and frame[column].dtype == object:
                names.update(frame[column].dropna().astype(str).unique())
    found = sorted(n for n in names if n.strip() and n.strip().lower() not in {"nan", "none"})
    try:
        ws._catalog_names = found
    except AttributeError:
        pass
    return found


def named_item(question: str, reason: Optional[str], ws: object) -> Optional[str]:
    """The shop's item or group a question names and a whole-shop P0 answer did not read.

    A name counts when the question holds at least half of its words other than units and
    sizes, either two of them with one a rare question word, or a size written into the name
    ("125w", "40x80"), or a rare word of six letters or more ("enterogermina"). A name word
    off by a letter counts when the question's word is no question word ("bong" for "bom" is
    a word; "maxilte" for "maxilite" is not). On the wild sets it flagged 9 whole-shop answers,
    all wrong, and none of canon's or the perturbed set's.
    """
    if ws is None or not SHOP_WIDE_REASON.search(reason or ""):
        return None
    from datamate.question.entity_linker import GENERIC_WORDS, one_edit
    from datamate.question.normalizer import load_vocab
    vocab = load_vocab()
    asked = set(fold_tokens(question))
    said = set(fold_tokens(reason or ""))
    best: Optional[tuple[int, str]] = None
    for name in catalog_names(ws):
        words = [t for t in dict.fromkeys(fold_tokens(name))
                 if t not in GENERIC_WORDS and not t.isdigit() and (len(t) >= 3 or any(ch.isdigit() for ch in t))]
        if not words:
            continue
        hits = [t for t in words if t in asked or (len(t) >= 5 and vocab.get(t, 0) < COMMON_QUESTION_WORD and any(
            len(w) >= 5 and w not in vocab and one_edit(t, w) for w in asked))]
        if len(hits) < 0.5 * len(words) or set(hits) <= said:
            continue
        rare = [t for t in hits if vocab.get(t, 0) < COMMON_QUESTION_WORD]
        sized = [t for t in hits if any(ch.isdigit() for ch in t) and any(ch.isalpha() for ch in t)]
        if (len(hits) >= 2 and rare) or sized or any(len(t) >= 6 for t in rare):
            if best is None or len(hits) > best[0]:
                best = (len(hits), name)
    return best[1] if best else None


def contradiction(question: str, answer_type: Optional[str], reason: Optional[str]) -> Optional[str]:
    """Why the P0 answer does not answer the question, or None when nothing contradicts it."""
    if answer_type in (None, "abstain", "unanswerable"):
        return None
    words = " ".join(fold_tokens(question))
    reason_str = reason or ""
    reason_fold = " ".join(fold_tokens(reason_str))
    if STATUS_REASON.search(reason_str) and not STATUS_WORDS.search(words):
        return "order_status"
    if ORDER_COUNT_REASON.search(reason_str) and COUNT_CONDITION.search(words):
        return "count_condition"  # "đơn ghi nợ có hạn trả sau ngày hôm nay là mấy đơn" answered with every order
    if ORDER_COUNT_REASON.search(reason_str) and (re.search(r"nhom hang|danh muc|loai hang", words) or PRODUCT_GROUP.search(words)):
        return "category_vs_order_count"  # "có mấy đơn mua đồ nhóm gia dụng" answered with every order
    if answer_type == "number" and COUNTS_PEOPLE.search(words) and AMOUNT_REASON.search(reason_fold) and "so khach" not in reason_fold:
        return "count_vs_amount"  # "đếm khách còn thiếu tiền được bao nhiêu người" answered with the debt total
    if answer_type in ("number", "percent") and ASKS_ENTITY.search(words) and not ASKS_AMOUNT.search(words):
        return "asks_entity"  # "mặt hàng nào thu về nhiều tiền nhất" names an item, not an amount
    if answer_type in SCALAR_TYPES and TWO_VALUES.search(words):
        return "two_values"
    if STOCK_CHANGE.search(words) and not PURCHASE_REASON.search(reason_str):
        return "stock_change"
    if re.search(r"\bnhap (?:ve|vo|vao)\b|\bnhap (?:bao nhieu|bnhiu|bn|may)\b", words) and re.search(r"\bE3\b|specific product", reason_str, re.IGNORECASE):
        return "purchase_vs_sales"  # "nhập về bao nhiêu viên X" answered with what was sold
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
    # hieple241 listed "nhóm mắt mũi", "nhóm vitamin", "nhóm tiêu hoá"; PRODUCT_GROUP covers any product group.
    if (re.search(r"nhom hang|danh muc|loai hang", words) or PRODUCT_GROUP.search(words)) and TOTAL_REVENUE_REASON.search(reason_str):
        return "category_vs_total_revenue"
    if re.search(r"\b(bao nhieu|may)\s+(noi|lon|ly|chai|hop|goi)\b", words) and TOTAL_REVENUE_REASON.search(reason_str):
        return "unit_quantity_vs_total_revenue"
    if UNIT_ASKED.search(words) and not re.search(r"\btien\b|doanh thu", words) and TOTAL_REVENUE_REASON.search(reason_str):
        return "unit_quantity_vs_total_revenue"  # "tháng 11 bán được bao nhiêu kg" answered with the month's revenue
    if COUNT_ASKED.search(words) and TOTAL_REVENUE_REASON.search(reason_str):
        return "count_vs_total_revenue"  # "có nhiêu đơn tiền hàng từ 70k trở lên" answered with revenue
    if answer_type in SCALAR_TYPES and re.search(r"\btung thang\b|\bmoi thang\b|\blan luot\b", words) and TOTAL_REVENUE_REASON.search(reason_str):
        return "sequence_vs_total_revenue"
    if answer_type in SCALAR_TYPES and PER_PART.search(words) and TOTAL_REVENUE_REASON.search(reason_str):
        return "per_part_vs_total_revenue"  # "đơn Zalo và đơn điện thoại, mỗi kênh bao nhiêu" asks one value per channel
    if answer_type in SCALAR_TYPES and AVERAGE_WORDS.search(words) and TOTAL_REVENUE_REASON.search(reason_str):
        return "average_vs_total_revenue"  # "doanh thu bình quân mỗi đơn" is an average, not the period's total
    if answer_type == "number" and DELIVERED_SO_FAR.search(words) and re.search(r"so luong san pham|specific product", reason_fold):
        return "delivered_vs_sold"  # "đặt từ tháng trước, giờ đã giao được mấy bao" counts deliveries, not the month's sales
    if answer_type in ("list", "string") and COUNTS_CUSTOMERS.search(words) and not ASKS_ENTITY.search(words) \
            and re.search(r"ranking|xep hang", reason_fold):
        return "count_vs_ranking"  # "mấy khách mới làm thẻ thành viên" is a number, not a ranking
    if answer_type == "number" and COUNTS_CUSTOMERS.search(words) and ORDER_THRESHOLD_REASON.search(reason_fold):
        return "customers_vs_order_threshold"  # "bao nhiêu khách có ít nhất 5 đơn" counts customers, not orders over an amount
    if answer_type in SCALAR_TYPES:
        if re.search(r"lai gop|loi nhuan gop|lai rong|loi nhuan", words) and TOTAL_REVENUE_REASON.search(reason_str):
            return "profit_vs_total_revenue"
        if re.search(r"ca sang|ca chieu|ca toi", words) and TOTAL_REVENUE_REASON.search(reason_str):
            return "shift_vs_total_revenue"
        if re.search(r"\b(?:shopee|lazada|tiktok|grab|baemin|fanpage|website|online|kenh)\b", words) and not re.search(r"\b(?:dien thoai|zalo|tai quay|cua hang)\b", words) and TOTAL_REVENUE_REASON.search(reason_str):
            return "channel_vs_total_revenue"

    if re.search(r"dien thoai|zalo|kenh|tai quay", words) and PRODUCT_RANKING_REASON.search(reason_str):
        return "channel_vs_ranking"
    if re.search(r"ai la khach|khach hang nao|khach nao", words) and re.search(r"so luong don|order count", reason_str, re.IGNORECASE):
        return "customer_vs_order_count"
    if re.search(r"het hang\b", words) and (re.search(r"het han\b|lo het han\b", reason_str, re.IGNORECASE) or re.search(r"het han\b", reason_fold)):
        return "stock_vs_expiry"
    if re.search(r"don gia|gia ban|gia bao nhieu", words) and re.search(r"sold weight / count", reason_str, re.IGNORECASE):
        return "price_vs_count"
    if PRICE_ASKED.search(words) and SPECIFIC_PRODUCT_REASON.search(reason_str):
        return "price_vs_quantity"  # "sinh tố bơ giá bao nhiêu một ly" answered with the cups sold
    if re.search(r"product unit price", reason_str, re.IGNORECASE) and not re.search(r"\b(?:gia|don gia)\b", words):
        # the unit-price branch matches "gia" inside "giặt" ("nước giặt xả … tiền bán bao nhiêu"): no price was asked
        return "price_unasked"
    if reason_str == "Unit quantity sold":
        return "unfiltered_unit_quantity"
    return None
