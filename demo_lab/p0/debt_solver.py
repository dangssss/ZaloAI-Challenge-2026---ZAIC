"""Deterministic solver for Rulebook §4 customer debt questions.

Covers:
- Total outstanding debt (số tiền khách còn nợ cửa hàng đến hết ngày X)
- Number of debtors (số khách còn nợ đến hết ngày X)
- Aged debt (nợ có tuổi quá / hơn / trên / từ N ngày)
- Debt age buckets (list 3 số: 0-7 ngày, 8-15 ngày, trên 15 ngày)
- Debt repaid in period (tiền trả bớt nợ trong kỳ)
- Top debtors table (bảng N khách nợ nhiều nhất)
"""

from __future__ import annotations

import operator
import re
from typing import Any, Optional, Tuple

import pandas as pd

from demo_lab.engine.debt import aged_debt, debt_by_customer, debt_value
from demo_lab.engine.plan_context import (
    Period, PlanError, build_sales_context, check_coverage, customer_display,
    customer_name_key, product_key
)
from demo_lab.p0.rounding import half_up
from demo_lab.question.normalizer import fold

Result = Tuple[str, Any, float, str]
CONFIDENCE = 0.95


def _q(text: str) -> str:
    return fold(text)


def _extract_age_condition(q: str) -> Optional[Tuple[Any, float]]:
    """Extract age comparison and day count from query."""
    # "qua 15 ngay", "hon 7 ngay", "tren 30 ngay", "duoi 15 ngay", "tu 15 ngay tro len"
    m = re.search(r"\btu\s+(\d+)\s+ngay\s+tro\s+len\b", q)
    if m:
        return operator.ge, float(m.group(1))

    m = re.search(r"\b(qua|hon|tren)\s+(\d+)\s+ngay\b", q)
    if m:
        return operator.gt, float(m.group(2))

    m = re.search(r"\b(duoi|it\s+hon)\s+(\d+)\s+ngay\b", q)
    if m:
        return operator.lt, float(m.group(2))

    return None


def solve_debt(question: str, as_of_date: str, ws: Any, temporal_engine: Any) -> Optional[Result]:
    """Main entrypoint for Rulebook §4 debt queries."""
    q = _q(question)

    # Fast exclusion: Must mention debt concepts
    if not re.search(r"\b(no|cong no|tuoi no|mua chiu|tra no|thu no|chua tra|con thieu)\b", q):
        return None

    # Exclude conjunctive debt queries handled by solve_customer_debt_changes
    # e.g., "no them, tra duoc" or "mua chiu them ... va tra bot no"
    if re.search(r"no them.*tra duoc|mua chiu them.*tra bot|hai so.*no them", q):
        return None

    # Exclude questions about profit or revenue shares
    if re.search(r"\b(lai gop|lai rong|ty le|ti le|phan tram|%|dong gop)\b", q):
        return None

    try:
        context = build_sales_context(ws)
    except Exception:
        return None

    # Determine reference date
    ref_date = as_of_date
    m_date = re.search(r"\b(202[4-6]-\d{2}-\d{2})\b", q)
    if m_date:
        ref_date = m_date.group(1)
    else:
        m_dm = re.search(r"\b(\d{1,2})[/ -](\d{1,2})(?:[/ -](\d{4}))?\b", question)
        if m_dm:
            day, month = int(m_dm.group(1)), int(m_dm.group(2))
            year = int(m_dm.group(3)) if m_dm.group(3) else int(as_of_date[:4])
            ref_date = f"{year:04d}-{month:02d}-{day:02d}"

    # 1. Debt Age Buckets (e.g., "nhom tuoi no 0-7 ngay, 8-15 ngay va tren 15 ngay")
    if re.search(r"0\s*[-–]\s*7.*8\s*[-–]\s*15.*15\s*ngay", q) or re.search(r"nhom tuoi no", q):
        try:
            check_coverage(context, Period(ref_date, ref_date))
            b1 = half_up(aged_debt(context, ref_date, lambda age, limit: 0 <= age <= 7, 0))
            b2 = half_up(aged_debt(context, ref_date, lambda age, limit: 8 <= age <= 15, 0))
            b3 = half_up(aged_debt(context, ref_date, lambda age, limit: age > 15, 0))
            return "list", [b1, b2, b3], CONFIDENCE, f"Nhóm tuổi nợ đến hết ngày {ref_date}"
        except PlanError as err:
            if err.reason in ("debt_payments_not_recorded", "debt_history_not_recorded"):
                return "unanswerable", None, 0.85, "§7 dữ liệu không có thông tin theo dõi công nợ/thanh toán"
            return None
        except Exception:
            return None

    # 2. Specific Aged Debt (e.g., "tuổi quá 15 ngày còn bao nhiêu tiền")
    age_cond = _extract_age_condition(q)
    if age_cond and re.search(r"con (?:no )?(?:tong cong )?(?:bao nhieu|bn|bnhiu|nhiu|may)|so tien|bao nhieu tien|con no tong cong", q):
        op, limit = age_cond
        try:
            check_coverage(context, Period(ref_date, ref_date))
            val = half_up(aged_debt(context, ref_date, op, limit))
            return "number", val, CONFIDENCE, f"Nợ có tuổi thoả điều kiện đến hết ngày {ref_date}"
        except PlanError as err:
            if err.reason in ("debt_payments_not_recorded", "debt_history_not_recorded"):
                return "unanswerable", None, 0.85, "§7 dữ liệu không có thông tin theo dõi công nợ/thanh toán"
            return None
        except Exception:
            return None

    # 3. Debt Repaid in Period (e.g., "tiền khách trả bớt nợ các đơn mua chịu được bao nhiêu")
    if re.search(r"tra bot no|da tra no|thu no|tien khach tra", q) and not re.search(r"top|khach nao|bang", q):
        # Determine period
        period: Optional[Period] = None
        if "thang nay" in q:
            period = Period(as_of_date[:7] + "-01", as_of_date)
        else:
            m_thang = re.search(r"\bthang\s+(\d{1,2})(?:[/ -](\d{4}))?\b", q)
            if m_thang:
                m_num = int(m_thang.group(1))
                y_num = int(m_thang.group(2)) if m_thang.group(2) else int(as_of_date[:4])
                start_p = f"{y_num:04d}-{m_num:02d}-01"
                # End of month
                end_p = pd.Timestamp(start_p).days_in_month
                end_str = f"{y_num:04d}-{m_num:02d}-{end_p:02d}"
                # If as_of_date is in that month and earlier than month-end, cap at as_of_date
                if as_of_date.startswith(f"{y_num:04d}-{m_num:02d}") and as_of_date < end_str:
                    end_str = as_of_date
                period = Period(start_p, end_str)

        if period is not None:
            try:
                check_coverage(context, period)
                val = half_up(debt_value(context, "debt_repaid", period, as_of_date))
                return "number", val, CONFIDENCE, f"Tiền trả bớt nợ kỳ {period.start}..{period.end}"
            except PlanError as err:
                if err.reason in ("debt_payments_not_recorded", "debt_history_not_recorded"):
                    return "unanswerable", None, 0.85, "§7 dữ liệu không có thông tin theo dõi công nợ/thanh toán"
                return None
            except Exception:
                return None

    # 4. Debtor Count (e.g., "số khách còn công nợ", "bao nhiêu khách còn nợ")
    if re.search(r"(so khach|bao nhieu khach|may khach|dem khach).*(con no|con cong no)", q) or \
       re.search(r"(con no|con cong no).*(so khach|bao nhieu khach|may khach)", q):
        try:
            check_coverage(context, Period(ref_date, ref_date))
            val = int(debt_value(context, "debtor_count", None, ref_date))
            return "number", val, CONFIDENCE, f"Số khách còn công nợ đến hết ngày {ref_date}"
        except PlanError as err:
            if err.reason in ("debt_payments_not_recorded", "debt_history_not_recorded"):
                return "unanswerable", None, 0.85, "§7 dữ liệu không có thông tin theo dõi công nợ/thanh toán"
            return None
        except Exception:
            return None

    # 5. Top Debtors Table (e.g., "top 3 khách có công nợ lớn nhất", "3 khách nào đang nợ nhiều nhất kèm số tiền")
    if re.search(r"(top \d+|\d+ khach|khach nao).*(no nhieu nhat|cong no lon nhat|no lon nhat)", q) or \
       re.search(r"bang.*(\d+ khach|khach).*no", q):
        try:
            check_coverage(context, Period(ref_date, ref_date))
            by_cust = debt_by_customer(context, ref_date)
            if by_cust.empty:
                return None

            limit_n = 3
            m_n = re.search(r"\b(\d+)\s+khach\b|\btop\s+(\d+)\b", q)
            if m_n:
                limit_n = int(m_n.group(1) or m_n.group(2))

            # Look up customer names
            cust_table = context.views.views.get("customers")
            name_map = {}
            if cust_table is not None and {"customer_code", "customer_name"} <= set(cust_table.columns):
                name_map = dict(zip(cust_table["customer_code"].astype(str), cust_table["customer_name"]))

            top = by_cust.sort_values(ascending=False).head(limit_n)
            rows = []
            for c_key, debt_amt in top.items():
                c_name = customer_display(context, c_key)
                if not c_name or c_name == str(c_key):
                    c_name = name_map.get(str(c_key), str(c_key))
                c_name = re.sub(r"\s*[-–]\s*\+?\d[\d\s]+$", "", str(c_name))
                c_name = re.sub(r"\s*\(\s*\+?\d[\d\s]+\s*\)$", "", str(c_name)).strip()
                rows.append([c_name, half_up(debt_amt)])

            table_data = {
                "columns": ["khach_hang", "so_tien_no"],
                "rows": rows
            }
            return "table", table_data, CONFIDENCE, f"Top {limit_n} khách nợ nhiều nhất đến hết ngày {ref_date}"
        except PlanError as err:
            if err.reason in ("debt_payments_not_recorded", "debt_history_not_recorded"):
                return "unanswerable", None, 0.85, "§7 dữ liệu không có thông tin theo dõi công nợ/thanh toán"
            return None
        except Exception:
            return None

    # 6. Total Outstanding Debt (e.g., "khách còn nợ cửa hàng tổng cộng bao nhiêu tính đến hết ngày X")
    if re.search(r"(con no|tien khach no|no chua thu|cong no).*(tong cong|bao nhieu|bn|bnhiu|nhiu)", q) or \
       re.search(r"(tong cong|bao nhieu|bn|bnhiu|nhiu).*(con no|tien khach no|no chua thu)", q):
        try:
            check_coverage(context, Period(ref_date, ref_date))
            val = half_up(debt_value(context, "debt_outstanding", None, ref_date))
            return "number", val, CONFIDENCE, f"Tổng công nợ còn lại đến hết ngày {ref_date}"
        except PlanError as err:
            if err.reason in ("debt_payments_not_recorded", "debt_history_not_recorded"):
                return "unanswerable", None, 0.85, "§7 dữ liệu không có thông tin theo dõi công nợ/thanh toán"
            return None
        except Exception:
            return None

    return None
