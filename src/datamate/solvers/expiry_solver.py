"""Solver for nearest expiring lot queries with remaining stock.

Rulebook §6:
- "lô acyclovir stella kem 5% tuýp 5g gần hết hạn nhất có hạn dùng ngày nào"
"""

from __future__ import annotations

import re
from typing import Any, Optional

from demo_lab.question.normalizer import fold

CONFIDENCE = 0.95
Result = tuple[str, Any, float, Optional[str]]


def _q(text: str) -> str:
    return re.sub(r"\s+", " ", fold(text))


def solve_nearest_expiry_lot(question: str, as_of_date: str, ws: Any, engine: Any) -> Optional[Result]:
    q = _q(question)
    if not any(k in q for k in ["gan het han nhat", "can date nhat", "can date nhut", "het han ngay nao", "hsd la ngay nao"]):
        return None
    if "san_pham" not in ws.tables or "lo_hang" not in ws.tables:
        return None
    try:
        prods = ws.duckdb_conn.execute("SELECT mahanghoa, tengoi FROM san_pham").fetchall()
        best_mhh = None
        best_name = None
        best_score = 0
        q_fold = fold(question)
        for mhh, name in prods:
            tokens = [t for t in fold(name).split() if len(t) > 2]
            if not tokens:
                continue
            matching = sum(1 for t in tokens if t in q_fold)
            score = matching / len(tokens)
            if score > best_score and matching >= 2:
                best_score = score
                best_mhh = mhh
                best_name = name
                
        if not best_mhh or best_score < 0.3:
            return None
            
        # Query remaining stock per lot as of as_of_date
        query = f"""
            SELECT l.hansudung
            FROM lo_hang l
            LEFT JOIN (
                SELECT cdl.malo, SUM(cdl.slquydoi) as sl
                FROM chi_tiet_don_lo cdl
                JOIN don_hang d ON cdl.mahoadon = d.mahoadon
                WHERE SUBSTR(d.thoigianlap, 1, 10) <= '{as_of_date}'
                  AND d.tinhtrang != 'Đã hủy'
                GROUP BY cdl.malo
            ) da_ban ON l.malo = da_ban.malo
            LEFT JOIN (
                SELECT cdl.malo, SUM(cdl.sltraquydoi) as sl
                FROM chi_tiet_don_lo cdl
                JOIN don_hang d ON cdl.mahoadon = d.mahoadon
                WHERE SUBSTR(d.thoigianlap, 1, 10) <= '{as_of_date}'
                  AND d.tinhtrang != 'Đã hủy'
                GROUP BY cdl.malo
            ) da_tra ON l.malo = da_tra.malo
            WHERE l.mahanghoa = '{best_mhh}'
              AND (l.slnhapquydoi - COALESCE(da_ban.sl, 0) + COALESCE(da_tra.sl, 0)) > 0
              AND l.hansudung >= '{as_of_date}'
            ORDER BY l.hansudung ASC
            LIMIT 1
        """
        row = ws.duckdb_conn.execute(query).fetchone()
        if row and row[0]:
            ans_date = str(row[0])[:10]
            return "date", ans_date, CONFIDENCE, f"§6 lô gần hết hạn nhất còn tồn {best_name}"
        return None
    except Exception:
        return None
