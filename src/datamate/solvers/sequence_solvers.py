"""Solvers for multi-month revenue sequences and dual channel/payment revenue lists.

Rulebook §1, §2, §9:
- Multi-month sequences: list of revenues in time order, e.g. [rev_m1, rev_m2, rev_m3].
- Trend questions: "dthu có tăng liên tục không", "doanh thu tháng sau có luôn cao hơn tháng trước không" -> boolean.
- Max month questions: "tháng nào bán được nhiều tiền nhất", "tháng nào doanh thu lớn nhất" -> date YYYY-MM.
- Dual channel/payment comparison: list of revenues in the order asked in the question, e.g. [rev_ch1, rev_ch2].
"""

from __future__ import annotations

import re
from typing import Any, Optional
import pandas as pd

from datamate.engine.plan_context import (
    Period, PlanError, SalesContext, build_sales_context, check_coverage,
    coded_values, resolve_period,
)
from datamate.question.normalizer import fold
from datamate.solvers.rounding import half_up

CONFIDENCE = 0.95
Result = tuple[str, Any, float, Optional[str]]

PAYMENT_KEYWORDS = {
    "chuyen khoan": "transfer",
    "chuyen_khoan": "transfer",
    "ngan hang": "transfer",
    "tien mat": "cash",
    "tien_mat": "cash",
    "tm": "cash",
    "vi dien tu": "ewallet",
    "vi_dien_tu": "ewallet",
    "vi": "ewallet",
    "cod": "cod",
    "the": "card",
    "the tin dung": "card",
    "the atm": "card",
    "ghi no": "debt",
    "cong no": "debt",
    "no": "debt",
}

CHANNEL_KEYWORDS = {
    "dien thoai": "phone",
    "dien_thoai": "phone",
    "dt": "phone",
    "zalo oa": "zalo",
    "zalo": "zalo",
    "tai quay": "counter",
    "tai_quay": "counter",
    "quay": "counter",
    "truc tiep": "counter",
    "pos": "pos",
    "facebook": "facebook",
    "fb": "facebook",
    "fanpage": "facebook",
    "shopee": "shopee",
    "lazada": "lazada",
    "tiki": "tiki",
    "san thuong mai dien tu": "marketplace",
    "thuong mai dien tu": "marketplace",
    "san tmdt": "marketplace",
    "tmdt": "marketplace",
    "san": "marketplace",
    "online": "online",
    "offline": "offline",
}


def _q(text: str) -> str:
    return re.sub(r"\s+", " ", fold(text))


def asked_months(q_raw: str, as_of_date: str) -> list[tuple[str, str, str]]:
    """Extract list of (YYYY-MM, start_date, end_date) in chronological order."""
    q = _q(q_raw).replace("->", " den ").replace("→", " den ")
    
    # 1. Range syntax: "tu thang M1[/Y1] (den|toi) [het ]thang M2/Y2"
    range_match = re.search(r"tu thang (\d{1,2})(?:[/ -](\d{4}))? (?:den|toi) (?:het )?thang (\d{1,2})[/ -](\d{4})", q)
    if range_match:
        m1 = int(range_match.group(1))
        y1 = int(range_match.group(2)) if range_match.group(2) else int(range_match.group(4))
        m2 = int(range_match.group(3))
        y2 = int(range_match.group(4))
        res = []
        cur_y, cur_m = y1, m1
        while (cur_y < y2) or (cur_y == y2 and cur_m <= m2):
            month_key = f"{cur_y:04d}-{cur_m:02d}"
            start = f"{month_key}-01"
            if cur_m == 12:
                end = f"{cur_y:04d}-12-31"
                cur_y += 1
                cur_m = 1
            else:
                next_m = pd.Timestamp(f"{cur_y:04d}-{cur_m+1:02d}-01") - pd.Timedelta(days=1)
                end = next_m.strftime("%Y-%m-%d")
                cur_m += 1
            res.append((month_key, start, end))
        if len(res) >= 2:
            return res

    # 1b. Months listed with the year once, at the end: "tháng 2, tháng 3, tháng 4/2026", "tháng 2, 3 và 4/2026"
    listed = re.search(r"\bthang ((?:\d{1,2}\s*(?:,|va|voi)\s*(?:thang\s+)?)+)(\d{1,2})\s*[/-]\s*(\d{4})\b", q)
    if listed:
        numbers = [int(n) for n in re.findall(r"\d{1,2}", listed.group(1))] + [int(listed.group(2))]
        year = int(listed.group(3))
        if all(1 <= n <= 12 for n in numbers) and numbers == sorted(set(numbers)):
            res = []
            for m in numbers:
                month_key = f"{year:04d}-{m:02d}"
                end = (pd.Timestamp(f"{month_key}-01") + pd.offsets.MonthEnd(0)).strftime("%Y-%m-%d")
                res.append((month_key, f"{month_key}-01", end))
            return res

    # 2. Months written any way ("T4/2026", "tháng 5 năm 2026", "06/2025", "th 5/25"), in the order
    #    asked; two of them with "từ ... đến/tới ..." between are a span (§2: both ends included)
    #    "tháng trước" / "tháng rồi" listed as an item (after a comma, "và", "với") is the month
    #    before the question's day; not "tháng trước đó / nữa", and not the other side of a
    #    comparison ("so với tháng trước", "tháng sau cao hơn tháng trước")
    mentions = []
    before = pd.Timestamp(as_of_date).replace(day=1) - pd.Timedelta(days=1)
    relative = "" if re.search(r"\bso (?:voi|sanh)\b", q) else \
        r"|(?:(?<=, )|(?<=\bva )|(?<=\bvoi ))thang (?:truoc|roi)\b(?! (?:do|nua|no)\b)"
    for found in re.finditer(r"(?<![\d/])(\d{1,2})\s*(?:/|-|\s+nam\s+)\s*(\d{4}|\d{2})(?![\d/])" + relative, q):
        if found.group(1) is None:
            if (before.year, before.month) not in mentions:
                mentions.append((before.year, before.month))
            continue
        m, y = int(found.group(1)), found.group(2)
        y = int(y) if len(y) == 4 else (2000 + int(y) if 20 <= int(y) <= 35 else None)
        if y and 1 <= m <= 12 and (y, m) not in mentions:
            mentions.append((y, m))
    if len(mentions) == 2 and mentions[0] < mentions[1] and re.search(r"\b(?:tu|trong \d thang)\b.*\b(?:den|toi)\b|\b(?:den|toi)\b", q):
        (y, m), last = mentions
        span = []
        while (y, m) <= last:
            span.append((y, m))
            y, m = (y + 1, 1) if m == 12 else (y, m + 1)
        mentions = span
    if len(mentions) >= 2:
        res = []
        for y, m in mentions:
            month_key = f"{y:04d}-{m:02d}"
            end = (pd.Timestamp(f"{month_key}-01") + pd.offsets.MonthEnd(0)).strftime("%Y-%m-%d")
            res.append((month_key, f"{month_key}-01", end))
        return res

    # 2b. Sequential list of explicit months from lead query part
    target_q = q.split(":")[0] if ":" in q else q
    matches = re.findall(r"(?:thang\s*)?(\d{1,2})[/-](\d{4})", target_q)
    if len(matches) >= 2:
        res = []
        seen = set()
        for m_str, y_str in matches:
            m, y = int(m_str), int(y_str)
            if 1 <= m <= 12 and 2000 <= y <= 2100:
                month_key = f"{y:04d}-{m:02d}"
                if month_key in seen:
                    continue
                seen.add(month_key)
                start = f"{month_key}-01"
                if m == 12:
                    end = f"{y:04d}-12-31"
                else:
                    next_m = pd.Timestamp(f"{y:04d}-{m+1:02d}-01") - pd.Timedelta(days=1)
                    end = next_m.strftime("%Y-%m-%d")
                res.append((month_key, start, end))
        if len(res) >= 2:
            return res

    # 3. "3 thang lien nhau ket thuc o thang M/Y"
    end_match = re.search(r"3 thang lien nhau ket thuc (?:o|tai) thang (\d{1,2})[/ -](\d{4})", q)
    if end_match:
        m_end, y_end = int(end_match.group(1)), int(end_match.group(2))
        end_ts = pd.Timestamp(f"{y_end:04d}-{m_end:02d}-01")
        res = []
        for offset in (2, 1, 0):
            ts = end_ts - pd.DateOffset(months=offset)
            y, m = ts.year, ts.month
            month_key = f"{y:04d}-{m:02d}"
            start = f"{month_key}-01"
            if m == 12:
                end = f"{y:04d}-12-31"
            else:
                next_m = pd.Timestamp(f"{y:04d}-{m+1:02d}-01") - pd.Timedelta(days=1)
                end = next_m.strftime("%Y-%m-%d")
            res.append((month_key, start, end))
        return res

    return []


def solve_sequence(question: str, as_of_date: str, ws: Any, engine: Any) -> Optional[Result]:
    """Solve multi-month consecutive revenue sequence, trend, or max month questions."""
    q = _q(question)
    # Check if asking about multi-month revenue
    has_rev_keyword = bool(re.search(r"doanh thu|dthu|thu ve|ban duoc|nhieu tien|it tien|xu huong", q))
    has_seq_keyword = bool(re.search(r"3 thang|tung thang|moi thang|lan luot|thu tu do|theo thu tu|tang lien tuc|cao hon|lon nhat|nhieu tien nhat|"
                                     r"it tien nhat|thap nhat|thang nao|so sanh", q) or
                           re.search(r"thang \d+[/ -]\d+.*thang \d+[/ -]\d+", q))
    if not (has_rev_keyword and has_seq_keyword):
        return None

    # Don't hijack percentage change or single customer spend questions
    if re.search(r"tang truong|thay doi %|phan tram|%|ty le|ti le|khach nao", q):
        return None

    months = asked_months(question, as_of_date)
    if len(months) < 2:
        return None

    try:
        context = build_sales_context(ws)
        # Check that periods are within shop coverage
        first_start, last_end = months[0][1], months[-1][2]
        check_coverage(context, Period(first_start, last_end))
        lines = context.lines

        revs: list[tuple[str, int]] = []
        for m_key, start, end in months:
            m_lines = lines[(lines["day"] >= start) & (lines["day"] <= end) & lines["order_valid"]]
            rev = m_lines["amount"].sum()
            revs.append((m_key, half_up((rev))))

        # Case 1: Asking for max revenue month
        if any(k in q for k in ["lon nhat", "cao nhat", "nhieu tien nhat", "thang nao", "thap nhat", "it tien nhat"]):
            lowest = bool(re.search(r"(?:thap|it|kem)(?: \w+)? nhat", q))
            pick = (min if lowest else max)(revs, key=lambda x: x[1])[0]
            return "date", pick, CONFIDENCE, ("§1/§2 tháng có doanh thu thấp nhất trong chuỗi" if lowest
                                               else "§1/§2 tháng có doanh thu cao nhất trong chuỗi")

        # Case 2: Asking for strictly increasing trend
        if any(k in q for k in ["tang lien tuc", "cao hon", "xu huong"]):
            # rising is over time: "T7 cao hơn T6, rồi T8 lại cao hơn T7" names the months out of order
            timeline = sorted(revs)
            is_increasing = all(timeline[i][1] < timeline[i+1][1] for i in range(len(timeline) - 1))
            return "boolean", is_increasing, CONFIDENCE, "§1/§2 xu hướng doanh thu qua các tháng"

        # Case 3: List of monthly revenues
        return "list", [x[1] for x in revs], CONFIDENCE, "§1/§2 doanh thu các tháng theo thứ tự thời gian"
    except PlanError as err:
        if err.reason in ("not_recorded", "outside_data"):
            return ("unanswerable", None, 0.80, "§7 kỳ hỏi nằm ngoài dữ liệu của shop")
        return None
    except Exception:
        return None


def solve_dual(question: str, as_of_date: str, ws: Any, engine: Any) -> Optional[Result]:
    """Solve dual payment method or dual channel revenue comparison questions."""
    q = _q(question)
    has_dual_keywords = re.search(r"doanh thu .* va doanh thu|dthu .* va dthu|moi loai (bao nhieu|bn|bnhiu|nhiu)|"
                                  r"lan luot (la bao nhieu|bao nhieu|bn)|tra loi hai so|hai so|" \
                                  r"(?:tung|moi)\s+(?:ben|kenh|hinh thuc|nguon)\s+(?:doanh thu|dthu|la)?\s*(?:bao nhieu|bn|bnhiu|nhiu)", q)
    if not has_dual_keywords:
        return None

    if re.search(r"tang truong|thay doi %|phan tram|%|ty le|ti le", q):
        return None

    pay_matches = []
    for kw, norm_val in PAYMENT_KEYWORDS.items():
        pattern = r"\b" + re.escape(kw) + r"\b"
        for m in re.finditer(pattern, q):
            pay_matches.append((m.start(), norm_val, kw))

    chan_matches = []
    for kw, norm_val in CHANNEL_KEYWORDS.items():
        pattern = r"\b" + re.escape(kw) + r"\b"
        for m in re.finditer(pattern, q):
            chan_matches.append((m.start(), norm_val, kw))

    target_type = None
    matches = []
    if len(pay_matches) >= 2 and len(chan_matches) < 2:
        target_type = "payment"
        matches = pay_matches
    elif len(chan_matches) >= 2 and len(pay_matches) < 2:
        target_type = "channel"
        matches = chan_matches
    elif len(pay_matches) >= 2 and len(chan_matches) >= 2:
        if min(m[0] for m in pay_matches) < min(m[0] for m in chan_matches):
            target_type = "payment"
            matches = pay_matches
        else:
            target_type = "channel"
            matches = chan_matches
    else:
        return None

    matches.sort(key=lambda x: x[0])
    seen_norm = set()
    ordered_items = []
    for _, norm_val, raw_kw in matches:
        if norm_val not in seen_norm:
            seen_norm.add(norm_val)
            ordered_items.append((norm_val, raw_kw))
        if len(ordered_items) == 2:
            break

    if len(ordered_items) < 2:
        return None

    try:
        period = resolve_period(engine, question, as_of_date)
        context = build_sales_context(ws)
        check_coverage(context, period)
        lines = context.lines
        in_period = lines[(lines["day"] >= period.start) & (lines["day"] <= period.end) & lines["order_valid"]]

        res = []
        if target_type == "payment":
            for norm_val, raw_kw in ordered_items:
                actual_codes = coded_values(context, "payment_method", raw_kw)
                if not actual_codes:
                    sub = in_period[in_period["payment"].str.lower().str.contains(raw_kw, na=False)]
                else:
                    sub = in_period[in_period["payment"].isin(actual_codes)]
                rev = sub["amount"].sum()
                res.append(half_up((rev)))
        else:
            for norm_val, raw_kw in ordered_items:
                actual_codes = coded_values(context, "channel", raw_kw)
                if not actual_codes:
                    sub = in_period[in_period["channel"].str.lower().str.contains(raw_kw, na=False)]
                else:
                    sub = in_period[in_period["channel"].isin(actual_codes)]
                rev = sub["amount"].sum()
                res.append(half_up((rev)))

        return "list", res, CONFIDENCE, f"§1 so sánh doanh thu hai {target_type}: {ordered_items[0][1]} vs {ordered_items[1][1]}"
    except PlanError as err:
        if err.reason in ("not_recorded", "outside_data"):
            return ("unanswerable", None, 0.80, "§7 kỳ hỏi nằm ngoài dữ liệu của shop")
        return None
    except Exception:
        return None
