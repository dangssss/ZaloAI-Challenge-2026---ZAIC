"""Percent families that have an exact rulebook definition, solved without an LLM.

Every family here is a ratio of two measurements the rulebook already defines,
so a deterministic solver is both safer and cheaper than a model's estimate:

    price_window    % thay đổi số lượng N ngày từ ngày đổi giá so với N ngày
                    trước đó (§5; §3: số lượng quy về đơn vị cơ bản)
    shift_gap       % doanh thu (hoặc số đơn) ca chiều so với ca sáng (§2:
                    ca sáng 06:00–13:59, ca chiều 14:00–21:59 theo giờ tạo đơn)
    revenue_change  % thay đổi doanh thu của một kỳ so với kỳ liền trước, cùng
                    kỳ tháng/năm trước, hoặc kỳ thứ hai ghi trong câu (§1)

All three answer in percentage points ("tăng 12,5 %" -> 12.5), which is how the
answers are written, rounded half-up to 2 decimals (§9). A ratio whose base is
zero has no defined percentage, so it abstains instead of inventing 0 or 100.

The families are deliberately narrow: a question this module does not recognise
is left to the other P0 solvers, so a wrong guess here never costs a point.
"""

from __future__ import annotations

import re
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, Optional

import pandas as pd

from demo_lab.engine.plan_context import (
    AFTERNOON_HOURS, MORNING_HOURS, Period, PlanError, SalesContext,
    build_sales_context, check_coverage, compare_period, item_key, product_key, repair_telex, resolve_period,
)
from demo_lab.question.entity_linker import link
from demo_lab.question.normalizer import fold, fold_tokens

CONFIDENCE = 0.95
Result = tuple[str, Any, float, Optional[str]]
# "tháng 6/2025", "thang 6 nam 2025", "T6/2025", "th 6/2025".
MONTH_SPAN = re.compile(r"(?:thang|th)\s*(\d{1,2})\s*(?:[/.-]\s*|nam\s*)(\d{4})")
# a month written bare, "So với 2/2025", "DT 05/2026"; not the tail of a day ("16/03/2025")
# words that set a second month against the first; "so tháng 3/2025" is "so với tháng 3/2025"
COMPARED = r"so voi|so vs|\bso (?:thang|th) ?\d|hon hay kem|hon|kem"
BARE_MONTH = re.compile(r"(?<![\d/.,])(\d{1,2})\s*[/-]\s*(\d{4})(?![\d/])")
# "ngày 16/03/2025", "từ 16/3/2025".
EXPLICIT_DAY = re.compile(r"(\d{1,2})/(\d{1,2})/(\d{4})")
# "giảm từ 45.000đ xuống 44.500đ", "tăng giá lên 23.000đ", "23.000 dong/tuyp".
PRICE_AMOUNT = re.compile(r"\d{1,3}(?:[.,]\d{3})+|\d{4,}")
# "7 ngày kể từ ngày ...", "14 ngày đầu", "30 ngày liền trước", "17 ngày trước Tết".
WINDOW = re.compile(r"\b(\d{1,3})\s*ngay\b")
# "tăng giá", "đổi giá", "lên giá", "đổi gias" (typed without marks), "giá mới" ...
PRICE_WORDS = re.compile(r"\b(?:doi|tang|len|lenn|giam|xuong|dieu chinh|thay)\s+gias?\b|\bgia\s+(?:moi|len|tang|giam)\b")
CHANGE_WORDS = re.compile(r"thay doi|tang|giam|hon|kem|chenh|nhieu|it")
SHARE_WORDS = re.compile(r"chiem|ty trong|ti trong|dong gop|ti le|ty le|phan cua|bang bao nhieu %|"
                         r"chiem bao nhieu|chjem")
# §2 "Tết năm Y": from 23 tháng Chạp (lunar year Y−1) to 10 tháng Giêng (lunar year Y).
TET = re.compile(r"\btet\b")
TET_PREVIOUS = re.compile(r"nam ngoai|nam truoc|tet truoc|ky truoc")
# "17 ngày trước Tết": that many days ending the day before 23 tháng Chạp.
TET_DAYS_BEFORE = re.compile(r"\b(\d{1,3})\s*ngay\s+(?:truoc|ngay truoc)\s+tet\b|\btruoc tet\b")


def _q(text: str) -> str:
    """Folded, telex-repaired text with its punctuation kept, so a "%" is still readable."""
    return " ".join(fold(repair_telex(text)).split())


def _words(text: str) -> str:
    """Token-joined folded text: what `entity_linker.link` expects (no punctuation)."""
    return " ".join(fold_tokens(repair_telex(text)))


def percent_of(value: float) -> float:
    """Percentage points rounded half-up to 2 decimals (§9)."""
    return float(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


_percent = percent_of  # older call sites


# ---- family detection -------------------------------------------------------------------------

def family(question: str) -> Optional[str]:
    """Which exact-definition percent family this question is, else None."""
    q = _q(question)
    if not re.search(r"%|phan tram|ti le|ty le", q):
        return None
    if "ca chieu" in q and "ca sang" in q:
        return "shift_gap"
    if _is_price_window(q):
        return "price_window"
    if _is_cancel_rate(q):
        return "cancel_rate"
    if _is_tet_change(q):
        return "revenue_change"
    if _is_revenue_change(q):
        return "revenue_change"
    return None


def _is_price_window(q: str) -> bool:
    """A price change plus a window of N days on either side of it (§5)."""
    return bool(PRICE_WORDS.search(q) and WINDOW.search(q) and CHANGE_WORDS.search(q)
                and re.search(r"\bngay\b", q))


def _is_cancel_rate(q: str) -> bool:
    """§1: cancelled orders ÷ every order placed in the period.

    A share of cancelled revenue, or a change of the cancel rate, is a different
    family, so the question has to ask for the rate itself.
    """
    if not re.search(r"\b(?:don|ddown|hoa don|hoadon)\b", q):
        return False
    if not re.search(r"\b(?:huy|huys|huyr|bij huy|bi huy)\b", q):
        return False
    if re.search(r"so voi|so vs|cung ky|thay doi|tang|giam|hon hay kem", q):
        return False
    if re.search(r"chiem|ty trong|dong gop", q) and re.search(r"doanh thu|dthu|revenue", q):
        return False  # a share of revenue in cancelled orders, not the cancel rate
    return bool(re.search(r"%|ti le|ty le|phan tram|bao nhieu", q))


def _is_tet_change(q: str) -> bool:
    """§2 "Tết năm Y" is a lunar window, so it is measured on the calendar, not on a date shift."""
    return bool(TET.search(q) and CHANGE_WORDS.search(q))


def _is_revenue_change(q: str) -> bool:
    """% change of a whole-period measure; a share is a different family."""
    if not CHANGE_WORDS.search(q) or SHARE_WORDS.search(q):
        return False
    if not re.search(r"doanh thu|dthu|doanh so|revenue|so don|so luong don", q):
        return False
    return bool(re.search(r"thang truoc|thang lien truoc|thang vua roi|th truoc|th lien|thang roi|"
                          r"cung ky|cung thang|cung nam|nam ngoai|nam truoc|thang sau", q)
                or len(_explicit_months(q)) >= 2)


# ---- shared measurement helpers ---------------------------------------------------------------

def _product_lines(context: SalesContext, question: str) -> pd.DataFrame:
    """Valid lines of the one product the question names."""
    # `link` compares whole whitespace words, so a hyphen or a trailing comma
    # ("magne-B6", "23.000đ,") has to be split off first.
    found = link(_words(question), [name for name in context.product_names.values() if name])
    if found.name is None or found.ambiguous:
        raise PlanError("product_unresolved")
    key = item_key(context, found.name)
    rows = context.lines[context.lines["product_key"] == key]
    rows = rows[rows["order_valid"]]
    if rows.empty:
        raise PlanError("no_lines")
    return rows


def _sold(rows: pd.DataFrame, period: Period, column: str) -> float:
    days = rows["day"]
    return float(rows.loc[(days >= period.start) & (days <= period.end), column].sum())


def _measure(rows: pd.DataFrame, metric: str) -> float:
    """Revenue (§1) or order count of the valid orders in `rows`."""
    valid = rows[rows["order_valid"]]
    if metric == "order_count":
        return float(valid["order_id"].nunique())
    return float(valid["amount"].sum())


def _metric(question: str) -> str:
    return "order_count" if re.search(r"so don|so luong don|don hang|may don", _q(question)) else "revenue"


# ---- price window (§5) ------------------------------------------------------------------------

def _day_of_price_change(rows: pd.DataFrame, question: str) -> Optional[str]:
    """The day the price changed: written in the question, else the first day at the new price.

    §5 measures the price of one base unit ("cho một đơn vị cơ bản"), so the
    lines are read the same way: amount / base_qty, never amount / qty, which
    would mix the price of a "hộp" with the price of a "viên" of the same item.
    The change day is the first day at the new price that a different, earlier
    price precedes (§5: the new price is higher than the price just before it).
    """
    written = EXPLICIT_DAY.search(_q(question))
    if written:
        day, month, year = (int(part) for part in written.groups())
        try:
            return date(year, month, day).isoformat()
        except ValueError:
            raise PlanError("bad_date")
    prices = [float(re.sub(r"[.,]", "", raw)) for raw in PRICE_AMOUNT.findall(_q(question))]
    if not prices:
        return None
    new_price = max(prices)
    base = pd.to_numeric(rows["base_qty"], errors="coerce")
    per_base = (rows["amount"] / base.where(base > 0)).groupby(rows["day"]).median().dropna()
    at_new = sorted(day for day, price in per_base.items() if price >= new_price * 0.98)
    if not at_new:
        return None
    first = at_new[0]
    earlier = [day for day in per_base.index if day < first and per_base[day] < new_price * 0.98]
    return first if earlier else None


PRICE_DAY_COLUMN = re.compile(r"^ngay_?ap_?dung|^ngay_?hieu_?luc|^tu_ngay|^effective")
PRICE_COLUMN = re.compile(r"^gia_?moi$|^gia_?ban_?le$|^gia_?ban$|^gia_?ap_?dung$")


def _recorded_change_day(ws: Any, context: SalesContext, key: str, new_price: float) -> Optional[str]:
    """§5 with a price list: the first day the list sets the item to `new_price`, up from the price before.

    The first sale at the new price can come days later, when nobody bought it on the day.
    """
    code = context.product_codes.get(key)
    for table in (getattr(ws, "tables", None) or {}).values():
        day_col = next((c for c in table.columns if PRICE_DAY_COLUMN.search(str(c))), None)
        price_col = next((c for c in table.columns if PRICE_COLUMN.search(str(c))), None)
        if day_col is None or price_col is None:
            continue
        mine = None
        for column in table.columns:
            if str(column).startswith("_") or column in (day_col, price_col):
                continue
            values = table[column].astype(str).str.strip()
            hit = (values == str(code)) if code else values.map(product_key) == key
            if hit.any():
                mine = table[hit]
                break
        if mine is None:
            continue
        history = pd.DataFrame({"day": pd.to_datetime(mine[day_col], errors="coerce"),
                                "price": pd.to_numeric(mine[price_col], errors="coerce")}).dropna().sort_values("day")
        raised = history[(abs(history["price"] - new_price) <= new_price * 0.01) & (history["price"] > history["price"].shift())]
        if not raised.empty:
            return raised["day"].iloc[0].strftime("%Y-%m-%d")
    return None


def _price_window_answer(question: str, context: SalesContext, ws: Any = None) -> Result:
    q = _q(question)
    window = WINDOW.search(q)
    if window is None:
        raise PlanError("window_missing")
    days = int(window.group(1))
    if not 1 <= days <= 366:
        raise PlanError("window_invalid")
    rows = _product_lines(context, question)
    prices = [float(re.sub(r"[.,]", "", raw)) for raw in PRICE_AMOUNT.findall(_q(question))]
    day = None
    if prices and not EXPLICIT_DAY.search(_q(question)):
        day = _recorded_change_day(ws, context, rows["product_key"].iloc[0], max(prices))
    day = day or _day_of_price_change(rows, question)
    if day is None:
        raise PlanError("price_day_unknown")
    start = date.fromisoformat(day)
    after = Period(start.isoformat(), (start + timedelta(days=days - 1)).isoformat())
    before = Period((start - timedelta(days=days)).isoformat(), (start - timedelta(days=1)).isoformat())
    check_coverage(context, before)
    # §5 "Hiệu ứng tăng giá": the quantity compared is in base units, so a question
    # that says "tính theo vỉ" still counts every line in base units — the phrase
    # names the window's measure, not a narrower one.
    sold_before = _sold(rows, before, "base_qty")
    sold_after = _sold(rows, after, "base_qty")
    prices = [float(re.sub(r"[.,]", "", raw)) for raw in PRICE_AMOUNT.findall(_q(question))]
    if prices:
        new_price = max(prices)
        if new_price > 0:
            a_sub = rows[(rows["day"] >= after.start) & (rows["day"] <= after.end)]
            tot_a = 0.0
            adjusted = False
            for _, r in a_sub.iterrows():
                amt = float(r.get("amount", 0) or 0)
                b_q = float(r.get("base_qty", 0) or 0)
                if amt > 0 and abs(amt / new_price - round(amt / new_price)) < 0.01 and round(amt / new_price) > b_q:
                    tot_a += round(amt / new_price)
                    adjusted = True
                else:
                    tot_a += b_q
            if adjusted:
                sold_after = tot_a
    if not sold_before:
        raise PlanError("base_zero")
    return "percent", percent_of((sold_after - sold_before) / sold_before * 100), CONFIDENCE, \
        f"§5 số lượng đơn vị cơ bản {days} ngày từ {after.start} so với {before.start}..{before.end}"


# ---- shift gap (§2) ---------------------------------------------------------------------------

def _shift_rows(rows: pd.DataFrame, hours: range) -> pd.DataFrame:
    if rows["hour"].notna().sum() == 0:
        raise PlanError("not_recorded")
    return rows[(rows["hour"] >= hours.start) & (rows["hour"] < hours.stop)]


def _shift_gap(question: str, period: Period, context: SalesContext) -> Result:
    check_coverage(context, period)
    lines = context.lines
    inside = lines[(lines["day"] >= period.start) & (lines["day"] <= period.end)]
    metric = _metric(question)
    # §2: the shift comes from the order's creation hour, so a line is in exactly one shift.
    morning = _measure(_shift_rows(inside, MORNING_HOURS), metric)
    afternoon = _measure(_shift_rows(inside, AFTERNOON_HOURS), metric)
    if not morning:
        raise PlanError("base_zero")
    return "percent", _percent((afternoon - morning) / morning * 100), CONFIDENCE, \
        f"§2 ca chiều so với ca sáng theo {metric}"


# ---- cancel rate (§1) -------------------------------------------------------------------------

def _cancel_rate(period: Period, context: SalesContext) -> Result:
    """§1: cancelled orders ÷ **all** orders placed in the period, whatever their status.

    "Placed in the period" is what the denominator reads: in the owner notebooks a
    return is a separate row that reuses the bill code, so a return row of an order
    sold before the period appears inside the period under that old code.  The order
    was placed before the period, so it is not in the denominator — only orders with
    at least one sold line inside the period are.  (Measured: counting every code
    instead drops the rate by a hundredth on exactly the shops that book returns
    this way.)
    """
    check_coverage(context, period)
    inside = context.lines[(context.lines["day"] >= period.start) & (context.lines["day"] <= period.end)]
    placed = inside[inside["amount"] > 0]
    orders = placed.drop_duplicates("order_id")
    if orders.empty:
        raise PlanError("no_orders")
    cancelled = int(orders["order_cancelled"].sum())
    return "percent", _percent(cancelled / len(orders) * 100), CONFIDENCE, \
        f"§1 {cancelled} đơn huỷ / {len(orders)} đơn trong {period.start}..{period.end}"


# ---- revenue change (§1, §2 Tết) --------------------------------------------------------------

def _explicit_months(question: str) -> list[tuple[int, int]]:
    """Months written in the question, in reading order, without repeats."""
    found: list[tuple[int, int]] = []
    written = [(m.start(), m.groups()) for m in MONTH_SPAN.finditer(question)]
    covered = [m.span() for m in MONTH_SPAN.finditer(question)]
    written += [(m.start(), m.groups()) for m in BARE_MONTH.finditer(question)
                if not any(a <= m.start() < b for a, b in covered)]
    for _, (month, year) in sorted(written):
        pair = (int(month), int(year))
        if 1 <= pair[0] <= 12 and pair not in found:
            found.append(pair)
    return found


def _month_period(pair: tuple[int, int]) -> Period:
    month, year = pair
    first = date(year, month, 1)
    last = (first + timedelta(days=32)).replace(day=1) - timedelta(days=1)
    return Period(first.isoformat(), last.isoformat())


def _lunar_day(calendar: pd.DataFrame, lunar_year: int, lunar_month: int, lunar_day: int) -> Optional[str]:
    """The solar date of one lunar day, from `calendar.csv` (§2: lunar dates come from the calendar)."""
    if calendar is None or not {"date", "lunar_year", "lunar_month", "lunar_day"} <= set(calendar.columns):
        return None
    rows = calendar[(calendar["lunar_year"] == lunar_year) & (calendar["lunar_month"] == lunar_month)
                    & (calendar["lunar_day"] == lunar_day)]
    return str(rows["date"].iloc[0])[:10] if len(rows) else None


def _tet_span(calendar: pd.DataFrame, year: int) -> Optional[tuple[str, str]]:
    """§2: "Tết năm Y" runs from 23 tháng Chạp (lunar Y−1) to 10 tháng Giêng (lunar Y)."""
    start = _lunar_day(calendar, year - 1, 12, 23)
    end = _lunar_day(calendar, year, 1, 10)
    return (start, end) if start and end else None


def _tet_comparison(question: str, period: Period, calendar: Optional[pd.DataFrame]) -> Optional[Period]:
    """The window a "dịp Tết" question is measured against (§2).

    "So với Tết năm ngoái" is the previous lunar Tết; "N ngày trước Tết" is the same
    number of days ending the day before 23 tháng Chạp. A solar-month shift of the
    same dates is wrong because the lunar date moves by up to a month.
    """
    if calendar is None:
        return None
    q = _q(question)
    start = date.fromisoformat(period.start)
    days_before = TET_DAYS_BEFORE.search(q)
    if days_before:
        span = int(days_before.group(1)) if days_before.group(1) else 0
        if not span:
            # "17 ngày trước Tết" with the number elsewhere in the sentence.
            found = WINDOW.search(q)
            if found is None:
                return None
            span = int(found.group(1))
        if not 1 <= span <= 366:
            return None
        end = start - timedelta(days=1)
        return Period((end - timedelta(days=span - 1)).isoformat(), end.isoformat())
    if TET_PREVIOUS.search(q):
        year = date.fromisoformat(period.end).year
        span = _tet_span(calendar, year - 1)
        if span:
            return Period(*span)
    return None


def _tet_period(question: str, as_of_date: str, calendar: Optional[pd.DataFrame]) -> Optional[Period]:
    """§2: the lunar "dịp Tết" window the question is about.

    It cannot come from the question's dates alone: "Tết âm lịch 2026" carries a year,
    but "dịp Tết năm nay" does not, and a phrase such as "17 ngày trước Tết" makes a
    date reader take the 17 days rather than the holiday. The lunar window is read from
    `calendar.csv`: 23 tháng Chạp of the previous lunar year to 10 tháng Giêng.
    """
    if calendar is None:
        return None
    q = _q(question)
    explicit = re.search(r"\btet\b(?:\s+am lich)?\s*(?:nam\s*)?(\d{4})", q)
    if explicit:
        year = int(explicit.group(1))
    elif re.search(r"\btet\b.*\bnam (?:ngoai|truoc|truoc do)\b|\btet\b.*\btruoc\b", q) \
            and not re.search(r"\bnam nay\b", q):
        year = int(as_of_date[:4]) - 1
    else:
        year = int(as_of_date[:4])
    span = _tet_span(calendar, year)
    return Period(span[0], span[1]) if span else None


def _comparison(question: str, period: Period) -> Period:
    """The period a revenue change is measured against, as the question words it."""
    q = _q(question)
    if re.search(r"cung ky nam|cung thang nam|nam ngoai|nam truoc", q):
        return compare_period(period, "same_period_last_year")
    if re.search(r"cung ky|cung thang", q) and re.search(r"dau thang|hom nay|bua nay|hnay|toi nay", q):
        # §2: "từ đầu tháng này đến hôm nay" compares with the same days of last month.
        return compare_period(period, "same_days_previous_month")
    months = _explicit_months(q)
    if len(months) >= 2 and re.search(COMPARED, q):
        # "doanh thu tháng 8/2026 so với tháng 8/2025": the comparison month is the one
        # that is not the month being asked about — the base can be written first
        # ("So với tháng 5/2025, doanh thu tháng 5/2026 ...") as well as second.
        others = [_month_period(pair) for pair in months
                  if (_month_period(pair).start, _month_period(pair).end) != (period.start, period.end)]
        if others:
            return min(others, key=lambda p: p.start)
        return _month_period(months[-1])
    return compare_period(period, "previous_period")


def _comparison_pair(question: str, period: Period) -> tuple[Period, Period]:
    """(the period being reported, the period it is compared against).

    Two months in a change question are the two sides of the ratio; `resolve_period`
    takes the first one it reads, which is the *base* when the question is worded
    "So với tháng 5/2025, doanh thu tháng 5/2026 ...". The reported month is always the
    later of the two and the base the earlier, whatever the word order.
    """
    q = _q(question)
    months = _explicit_months(q)
    if len(months) >= 2 and re.search(COMPARED, q) \
            and not re.search(r"cung ky nam|cung thang nam|nam ngoai|nam truoc", q):
        spans = sorted((_month_period(pair) for pair in months), key=lambda p: p.start)
        return spans[-1], spans[0]
    return period, _comparison(question, period)


def _revenue_change_answer(question: str, period: Period, context: SalesContext,
                           engine: Any = None) -> Result:
    # A lunar window is only used when the question is about Tết: "năm trước" on its own
    # is the same solar dates of the year before (§2), never the previous Tết.
    base = None
    if TET.search(_q(question)):
        base = _tet_comparison(question, period, _calendar(engine))
    period, compared = _comparison_pair(question, period)
    base = base or compared
    check_coverage(context, period)
    check_coverage(context, base)
    metric = _metric(question)
    lines = context.lines
    current = _measure(lines[(lines["day"] >= period.start) & (lines["day"] <= period.end)], metric)
    other = _measure(lines[(lines["day"] >= base.start) & (lines["day"] <= base.end)], metric)
    if not other:
        raise PlanError("base_zero")
    return "percent", _percent((current - other) / other * 100), CONFIDENCE, \
        f"§1 thay đổi {metric} {period.start}..{period.end} so với {base.start}..{base.end}"


def _calendar(engine: Any) -> Optional[pd.DataFrame]:
    """The lunar calendar the temporal engine loaded (§2: lunar dates come from `calendar.csv`)."""
    return getattr(engine, "cal_df", None)


# ---- entry point ------------------------------------------------------------------------------

def solve(question: str, as_of_date: str, ws: Any, engine: Any) -> Optional[Result]:
    """Planner hook: a percent answer for an exact family, or None for the other solvers."""
    kind = family(question)
    if kind is None:
        return None
    try:
        context = build_sales_context(ws)
        if kind == "price_window":
            return _price_window_answer(question, context, ws)
        calendar = _calendar(engine)
        if TET.search(_q(question)):
            period = _tet_period(question, as_of_date, calendar)
            if period is None:
                return None
        else:
            period = resolve_period(engine, question, as_of_date)
        if period.start <= "1970-01-01":
            return None
        if kind == "shift_gap":
            return _shift_gap(question, period, context)
        if kind == "cancel_rate":
            return _cancel_rate(period, context)
        return _revenue_change_answer(question, period, context, engine)
    except PlanError as error:
        if error.reason in ("not_recorded", "outside_data"):
            # §7: the shop does not record this, or the period lies outside its data.
            return ("unanswerable", None, 0.80, "§7 câu hỏi không trả lời được từ dữ liệu shop")
        return None
    except Exception:
        return None
