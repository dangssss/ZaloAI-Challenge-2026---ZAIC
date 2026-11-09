"""Shares with an exact rulebook definition, solved without an LLM.

A share is one measure over another in the same period. The rulebook fixes both
sides, so the answer is a single deterministic ratio:

    category share      doanh thu nhóm hàng / doanh thu cả shop (§3 "Nhóm hàng";
                        §1: mẫu số tính cả dòng Phí phục vụ)
    active ingredient   doanh thu thuốc có hoạt chất ghi đúng như vậy / doanh thu
                        cả shop (§6 "Doanh thu theo hoạt chất": thuốc phối hợp là
                        một loại riêng, không cộng vào từng hoạt chất)
    prescription share  doanh thu thuốc kê đơn / doanh thu cả shop (§6)
    channel share       doanh thu đơn bán qua kênh / doanh thu cả shop (§1)
    payment share       doanh thu đơn ghi hình thức đó / doanh thu cả shop
                        (§1 "Doanh thu theo hình thức thanh toán": đơn ghi nợ
                        không tính vào tiền mặt, đơn COD là hình thức riêng)
    customer group      doanh thu nhóm khách / doanh thu cả shop, mẫu số tính cả
                        đơn vãng lai (§1 "Doanh thu theo nhóm khách")
    loyalty             số khách có >= N đơn / số khách đã mua trong kỳ (§1/§3)

The dimension comes from the shop's own vocabulary, never from a guess: a
question naming a group the shop does not have, or naming two of them, is left
to the other solvers so a wrong share is never submitted.
"""

from __future__ import annotations

import re
from typing import Any, Optional

import pandas as pd

from datamate.engine.plan_context import (
    Period, PlanError, SalesContext, build_sales_context, check_coverage, coded_values,
    repair_telex, resolve_period,
)
from datamate.solvers.percent_solvers import percent_of
from datamate.question.normalizer import fold, fold_tokens

CONFIDENCE = 0.95
Result = tuple[str, Any, float, Optional[str]]

# "chiếm bao nhiêu %", "tỉ trọng", "đóng góp", "phần của", "bằng bao nhiêu %".
SHARE_WORDS = re.compile(r"chiem|ty trong|ti trong|dong gop|phan cua|ti le|ty le|phan tram|%")
# A change compares two periods ("so với tháng trước", "tăng hay giảm"), which a
# share never does. A bare "giảm" is not enough: "nhóm giảm đau hạ sốt" is a
# category name, and reading it as a change loses the whole question (§3).
CHANGE_WORDS = re.compile(r"so voi|so vs|cung ky|hon hay kem|nhieu hay it|nhiu hay it|it hon|nhieu hon|"
                          r"chenh lech|thay doi|bien dong|"
                          r"\b(?:tang|giam)\s*(?:/|hay|hoac)\s*(?:tang|giam)\b|"
                          r"\btang\b.*\bgiam\b|\bgiam\b.*\btang\b")
# §5 price-window questions ask for a quantity change around a new price, never a share.
PRICE_CHANGE = re.compile(r"doi gia|doi gias|tang gia|len gia|lenn gia|giam gia|gia moi|"
                          r"\b(?:tang|giam|len)\s+(?:len|tu|xuong)\b|"
                          r"ban duoc|luong ban|so luong ban")
# The loyalty share: "khách mua từ N đơn trở lên chiếm bao nhiêu % số khách đã mua".
LOYALTY = re.compile(r"(\d+)\s*don")
LOYALTY_WHOLE = re.compile(r"so khach|khach da mua|khach co mua|so nguoi|khach hang da mua")
PRESCRIPTION = re.compile(r"ke don")
# The denominator has to be named: a share of *revenue*, not of anything else (§1/§3).
# A bare "%" is not enough — a price-window question also asks "bao nhiêu %", and a
# quantity change read as a category share is a wrong answer, not a missing one.
WHOLE_WORDS = re.compile(r"doanh thu|dthu|doanh so|revenue|tong tien ban|tien ban|"
                         r"tong thu|thu nhap")

DIMENSIONS = ("category", "active_ingredient", "channel", "payment", "customer_group")


def _q(text: str) -> str:
    """Folded, telex-repaired text with its punctuation kept, so a "%" or a "4 đơn" is readable."""
    return " ".join(fold(repair_telex(text)).split())


def family(question: str) -> Optional[str]:
    """The share family this question is, else None."""
    q = _q(question)
    if not SHARE_WORDS.search(q):
        return None
    if CHANGE_WORDS.search(q) or PRICE_CHANGE.search(q):
        return None  # a change or a price-window question, not a share
    if re.search(r"\bhuy\b|huyr|bij huy|don bi", q):
        return None  # a cancel rate, not a share
    if PRESCRIPTION.search(q):
        return "prescription"
    if LOYALTY.search(q) and LOYALTY_WHOLE.search(q):
        return "loyalty"
    if not WHOLE_WORDS.search(q):
        return None
    return "dimension"


def _period(engine: Any, question: str, as_of_date: str) -> Period:
    period = resolve_period(engine, question, as_of_date)
    if period.start <= "1970-01-01":
        raise PlanError("period_unresolved")
    return period


def _inside(context: SalesContext, period: Period) -> pd.DataFrame:
    days = context.lines["day"]
    return context.lines[(days >= period.start) & (days <= period.end)]


def _revenue(rows: pd.DataFrame) -> float:
    """§1 revenue of the valid orders in `rows`; service-fee lines count (they are revenue)."""
    return float(rows.loc[rows["order_valid"], "amount"].sum())


def _tokens(value: Any) -> frozenset[str]:
    return frozenset(fold_tokens(value))


def _most_specific(hits: list[str]) -> list[str]:
    """Drop a label that is only part of another named label (§3: do not merge groups)."""
    return [v for v in hits if not any(_tokens(v) < _tokens(other) for other in hits)]


def _exact_hits(question: str, values: list[str]) -> list[str]:
    """Labels written in the question exactly, marks included (§3: the exact name).

    Reading the marks matters: "trả" (to pay) is not "trà" (tea), and "nhóm giảm
    đau hạ sốt" names a category whose first word is also the word for "decrease".
    """
    text = " ".join(repair_telex(str(question)).lower().split())
    hits = [v for v in values if re.search(rf"(?<!\w){re.escape(v.strip().lower())}(?!\w)", text)]
    return _most_specific(hits)


def _folded_hits(question: str, values: list[str]) -> list[str]:
    """Labels the question writes as consecutive words, accent-folded.

    The words have to be adjacent. Matching them anywhere in the sentence would read
    "giá ... vỉ" (a price, a blister) as the category "gia vị", so a label counts only
    where the question spells it in one run of words (§3: the group's exact name).
    """
    words = fold_tokens(repair_telex(question))
    hits = []
    for value in values:
        tokens = fold_tokens(value)
        span = len(tokens)
        if span and any(words[i:i + span] == tokens for i in range(len(words) - span + 1)):
            hits.append(value)
    return _most_specific(hits)


def _coded_hits(question: str, context: SalesContext, dimension: str) -> set[str]:
    """The shop's own payment/channel codes a question phrase means ("tm" -> cash)."""
    if dimension not in ("channel", "payment"):
        return set()
    field = "channel" if dimension == "channel" else "payment_method"
    try:
        return coded_values(context, field, question)
    except PlanError:
        return set()


def _dimension_share(question: str, period: Period, context: SalesContext) -> Result:
    inside = _inside(context, period)
    whole = _revenue(inside)
    if not whole:
        raise PlanError("whole_zero")
    columns: dict[str, tuple[pd.Series, list[str]]] = {}
    for dimension in DIMENSIONS:
        if dimension not in inside:
            continue
        column = inside[dimension].fillna("").astype(str).str.strip()
        values = [v for v in column.unique() if v]
        if values:
            columns[dimension] = (column, values)
    # Three ways to read the question, in order of how exact they are: the label
    # written with its marks (§3 "the exact name"), the shop's own code for a
    # phrase, then the accent-folded words of a question typed without marks.
    readers = (
        lambda text, dim, values: set(_exact_hits(text, values)),
        lambda text, dim, values: _coded_hits(text, context, dim),
        lambda text, dim, values: set(_folded_hits(text, values)),
    )
    for read in readers:
        for dimension, (column, values) in columns.items():
            named = read(question, dimension, values) & set(values)
            if len(named) == 1:
                value = next(iter(named))
                part = _revenue(inside[column == value])
                return "percent", percent_of(part / whole * 100), CONFIDENCE, \
                    f"§1 tỉ trọng {dimension}={value} trên doanh thu {period.start}..{period.end}"
    raise PlanError("dimension_unresolved")


def _prescription_share(period: Period, context: SalesContext) -> Result:
    inside = _inside(context, period)
    if "prescription" not in inside:
        raise PlanError("prescription_unknown")
    whole = _revenue(inside)
    if not whole:
        raise PlanError("whole_zero")
    rx = inside["prescription"].fillna(False).astype(bool)
    part = _revenue(inside[rx])
    return "percent", percent_of(part / whole * 100), CONFIDENCE, \
        f"§6 doanh thu thuốc kê đơn trên doanh thu {period.start}..{period.end}"


def _loyalty_share(question: str, period: Period, context: SalesContext) -> Result:
    match = LOYALTY.search(_q(question))
    if match is None:
        raise PlanError("loyalty_threshold_missing")
    at_least = int(match.group(1))
    if not 1 <= at_least <= 365:
        raise PlanError("loyalty_threshold_invalid")
    inside = _inside(context, period)
    # §3: only orders that count are purchases, and a walk-in order has no customer,
    # so it is in neither side of the ratio.
    valid = inside[inside["order_valid"]]
    customers = valid.loc[valid["customer_key"].astype(str) != "", ["customer_key", "order_id"]]
    per_customer = customers.groupby("customer_key")["order_id"].nunique()
    if per_customer.empty:
        raise PlanError("no_customers")
    return "percent", percent_of(float((per_customer >= at_least).sum()) / len(per_customer) * 100), \
        CONFIDENCE, f"§1 tỉ lệ khách mua >= {at_least} đơn trong {period.start}..{period.end}"


def solve(question: str, as_of_date: str, ws: Any, engine: Any) -> Optional[Result]:
    """Planner hook: a percent answer for an exact share family, or None."""
    kind = family(question)
    if kind is None:
        return None
    try:
        period = _period(engine, question, as_of_date)
        context = build_sales_context(ws)
        check_coverage(context, period)
        if kind == "prescription":
            return _prescription_share(period, context)
        if kind == "loyalty":
            return _loyalty_share(question, period, context)
        return _dimension_share(question, period, context)
    except PlanError as error:
        if error.reason in ("not_recorded", "outside_data", "prescription_unknown"):
            # §7: the shop does not record this, or the period is outside its data.
            return ("unanswerable", None, 0.80, "§7 câu hỏi không trả lời được từ dữ liệu shop")
        return None
    except Exception:
        return None
