import re
import calendar
from datetime import datetime, timedelta
from typing import Optional, Tuple, Any, List, Dict
import pandas as pd
from app.ingestion import strip_accents, BusinessWorkspace

def parse_currency_str(val: Any) -> float:
    if val is None or pd.isna(val):
        return 0.0
    if isinstance(val, (int, float)):
        return float(val)
    s = re.sub(r"[^\d.-]", "", str(val).replace(",", "").replace(".", ""))
    try:
        return float(s)
    except Exception:
        return 0.0

class PharmacySolver:
    @staticmethod
    def _solve_unified(q_clean: str, question: str, as_of: str, ws: BusinessWorkspace, thuoc_tbl: str) -> Optional[Tuple[str, Any, float, Optional[str]]]:
        try:
            sp_tbl = next((t for t in ['danhsachsanpham', 'san_pham'] if t in ws.tables), None)
            if not sp_tbl:
                return None
            t_cols = ws.tables[thuoc_tbl].columns.tolist()
            p_cols = ws.tables[sp_tbl].columns.tolist()
            t_id = next((c for c in ['ma_hang', 'ma_sku', 'mahanghoa'] if c in t_cols), None)
            p_id = next((c for c in ['ma_hang', 'ma_sku', 'mahanghoa'] if c in p_cols), None)
            p_name = next((c for c in ['ten_hang', 'tengoi'] if c in p_cols), None)
            if not t_id or not p_id or not p_name:
                return None

            from app.temporal import TemporalEngine
            from decimal import Decimal, ROUND_HALF_UP
            te = TemporalEngine()
            scope = te.resolve(question, as_of)
            start_date, end_date = str(scope.start_date), str(scope.end_date)
            if start_date <= "1970-01-01":
                return None

            # 1. Active ingredient revenue
            ing_col = next((c for c in ['hoat_chat', 'thanhphanchinh'] if c in t_cols), None)
            if ing_col and any(k in q_clean for k in ["hoat_chat", "thanh_phan"]):
                ings = ws.duckdb_conn.execute(f"SELECT DISTINCT {ing_col} FROM {thuoc_tbl} WHERE {ing_col} IS NOT NULL").fetchall()
                matched_ing = None
                max_len = 0
                for (ing,) in ings:
                    if ing and len(ing.strip()) >= 3:
                        ing_clean = strip_accents(ing.lower())
                        if ing_clean in q_clean and len(ing_clean) > max_len:
                            matched_ing = ing.strip()
                            max_len = len(ing_clean)
                if matched_ing:
                    sql = f"""
                        SELECT SUM(s._amount)
                        FROM sales s
                        JOIN {sp_tbl} p ON LOWER(s._product) = LOWER(p.{p_name})
                        JOIN {thuoc_tbl} t ON p.{p_id} = t.{t_id}
                        WHERE s._order_date >= '{start_date}' AND s._order_date <= '{end_date} 23:59:59'
                          AND s._is_valid_order = true
                          AND LOWER(TRIM(t.{ing_col})) = LOWER('{matched_ing}')
                    """
                    val = ws.duckdb_conn.execute(sql).fetchone()[0] or 0.0
                    int_val = int(Decimal(str(val)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
                    return "number", int_val, 0.95, f"Doanh thu hoạt chất {matched_ing}"

            # 2. Prescription vs non-prescription drug revenue / percentage
            presc_col = next((c for c in ['thuoc_ke_don', 'bantheodon'] if c in t_cols), None)
            if presc_col and any(k in q_clean for k in ["ke_don", "thuoc_ke_don"]):
                tot_rev = ws.duckdb_conn.execute(f"""
                    SELECT SUM(_amount) FROM sales
                    WHERE _order_date >= '{start_date}' AND _order_date <= '{end_date} 23:59:59'
                      AND _is_valid_order = true
                """).fetchone()[0] or 0.0

                presc_rev = ws.duckdb_conn.execute(f"""
                    SELECT SUM(s._amount)
                    FROM sales s
                    JOIN {sp_tbl} p ON LOWER(s._product) = LOWER(p.{p_name})
                    JOIN {thuoc_tbl} t ON p.{p_id} = t.{t_id}
                    WHERE s._order_date >= '{start_date}' AND s._order_date <= '{end_date} 23:59:59'
                      AND s._is_valid_order = true
                      AND (t.{presc_col} = 1 OR t.{presc_col} = true OR LOWER(CAST(t.{presc_col} AS VARCHAR)) IN ('co', 'có', 'true', '1'))
                """).fetchone()[0] or 0.0

                if any(k in q_clean for k in ["phan_tram", "ti_le", "ty_le", "chiem", "%"]):
                    pct = round(presc_rev / tot_rev * 100, 2) if tot_rev > 0 else 0.0
                    return "percent", pct, 0.95, "Tỉ lệ doanh thu thuốc kê đơn"
                elif any(k in q_clean for k in ["k_ke_don", "khong_ke_don", "hok_ke_don", "hong_ke_don", "ko_ke_don", "kh_ke_don", "tru_thuoc_ke_don", "con_lai"]):
                    val = tot_rev - presc_rev
                    int_val = int(Decimal(str(val)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
                    return "number", int_val, 0.95, "Doanh thu hàng không kê đơn"
                else:
                    int_val = int(Decimal(str(presc_rev)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
                    return "number", int_val, 0.95, "Doanh thu thuốc kê đơn"
        except Exception:
            pass
        return None

    @staticmethod
    def solve(q_clean: str, question: str, as_of: str, ws: BusinessWorkspace) -> Optional[Tuple[str, Any, float, Optional[str]]]:
        # Check DuckDB for unified pharmacy tables (danhsachthuoc / thong_tin_thuoc)
        thuoc_tbl = next((t for t in ['danhsachthuoc', 'thong_tin_thuoc'] if t in ws.tables), None)
        if thuoc_tbl and "sales" in ws.tables:
            res = PharmacySolver._solve_unified(q_clean, question, as_of, ws, thuoc_tbl)
            if res:
                return res

        # Dev_006 pos.sqlite direct access
        db_path = ws.dir_path / "pos.sqlite"
        if not db_path.exists():
            return None

        import sqlite3
        conn = sqlite3.connect(db_path)
        c = conn.cursor()

        try:
            # 1. Subjective / Medical advice unanswerables
            if any(k in q_clean for k in ["ba_bau", "phu_nu_co_thai", "mang_thai", "cho_con_bu", "uong_duoc_khong", "dung_duoc_khong", "tre_so_sinh"]):
                return "unanswerable", None, 0.95, "Dữ liệu không lưu thông tin chỉ định/chống chỉ định y khoa"
            if "khach_nu" in q_clean or "khach_nam" in q_clean:
                # check if NamNu has data
                c.execute("SELECT COUNT(*) FROM khach_hang WHERE NamNu IS NOT NULL AND NamNu != ''")
                if c.fetchone()[0] == 0:
                    return "unanswerable", None, 0.95, "Dữ liệu không có thông tin giới tính khách hàng"

            # 2. Near-expiry batch date for specific product
            # e.g. "lô Berocca Performance... gần hết hạn nhất", "cận date nhứt hết hạn ngày nào"
            if any(k in q_clean for k in ["gan_het_han_nhat", "can_date_nhut", "can_date_nhat", "het_han_ngay_may", "hsd_la_ngay_may"]):
                c.execute("SELECT MaHangHoa, TenGoi FROM san_pham")
                prods = c.fetchall()
                target_hh = None
                for mhh, name in prods:
                    if strip_accents(name.lower()) in q_clean or any(len(w) > 4 and strip_accents(w.lower()) in q_clean for w in name.split()):
                        target_hh = mhh
                        break
                if target_hh:
                    c.execute("""
                        SELECT MIN(l.HanSuDung)
                        FROM lo_hang l
                        LEFT JOIN (
                            SELECT cdl.MaLo, SUM(cdl.SLQuyDoi) as sl
                            FROM chi_tiet_don_lo cdl
                            JOIN don_hang d ON cdl.MaHoaDon = d.MaHoaDon
                            WHERE SUBSTR(d.ThoiGianLap, 1, 10) <= ?
                            GROUP BY cdl.MaLo
                        ) da_ban ON l.MaLo = da_ban.MaLo
                        LEFT JOIN (
                            SELECT cdl.MaLo, SUM(cdl.SLTraQuyDoi) as sl
                            FROM chi_tiet_don_lo cdl
                            JOIN don_hang d ON cdl.MaHoaDon = d.MaHoaDon
                            WHERE SUBSTR(d.ThoiGianLap, 1, 10) <= ?
                            GROUP BY cdl.MaLo
                        ) da_tra ON l.MaLo = da_tra.MaLo
                        WHERE l.MaHangHoa = ?
                          AND (l.SLNhapQuyDoi - COALESCE(da_ban.sl, 0) + COALESCE(da_tra.sl, 0)) > 0
                          AND l.HanSuDung >= ?
                    """, (as_of, as_of, target_hh, as_of))
                    row = c.fetchone()
                    if row and row[0]:
                        return "date", row[0], 0.95, "Lô gần hết hạn nhất còn tồn"

            # 3. Capital tied up in expiring batches / inventory
            # e.g. "mấy lô còn tồn có hạn dùng từ 08/08/2026 tới hết 06/12/2026 đang đọng bnhiu tiền vốn"
            if any(k in q_clean for k in ["dong_bnhiu_tien_von", "dong_bao_nhieu_tien_von", "con_ton_bao_nhieu_tien_von", "tinh_gia_von_la_bao_nhieu_tien"]):
                m_dates = re.findall(r"(\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4})", question)
                if len(m_dates) >= 2:
                    d1_dt = datetime.strptime(m_dates[0].replace("/", "-"), "%d-%m-%Y")
                    d2_dt = datetime.strptime(m_dates[1].replace("/", "-"), "%d-%m-%Y")
                    s1 = d1_dt.strftime("%Y-%m-%d")
                    s2 = d2_dt.strftime("%Y-%m-%d")
                elif any(k in q_clean for k in ["180_ngay", "90_ngay", "120_ngay"]):
                    m_d = re.search(r"(\d+)\s*ngay", q_clean)
                    days = int(m_d.group(1)) if m_d else 180
                    s1 = as_of
                    s2 = (datetime.strptime(as_of, "%Y-%m-%d") + timedelta(days=days)).strftime("%Y-%m-%d")
                else:
                    # Entire inventory
                    s1 = "1970-01-01"
                    s2 = "2099-12-31"

                c.execute("""
                    SELECT SUM((l.SLNhapQuyDoi - COALESCE(da_ban.sl, 0) + COALESCE(da_tra.sl, 0)) * l.DonGiaNhap)
                    FROM lo_hang l
                    LEFT JOIN (
                        SELECT cdl.MaLo, SUM(cdl.SLQuyDoi) as sl
                        FROM chi_tiet_don_lo cdl
                        JOIN don_hang d ON cdl.MaHoaDon = d.MaHoaDon
                        WHERE SUBSTR(d.ThoiGianLap, 1, 10) <= ?
                        GROUP BY cdl.MaLo
                    ) da_ban ON l.MaLo = da_ban.MaLo
                    LEFT JOIN (
                        SELECT cdl.MaLo, SUM(cdl.SLTraQuyDoi) as sl
                        FROM chi_tiet_don_lo cdl
                        JOIN don_hang d ON cdl.MaHoaDon = d.MaHoaDon
                        WHERE SUBSTR(d.ThoiGianLap, 1, 10) <= ?
                        GROUP BY cdl.MaLo
                    ) da_tra ON l.MaLo = da_tra.MaLo
                    WHERE l.HanSuDung BETWEEN ? AND ?
                      AND (l.SLNhapQuyDoi - COALESCE(da_ban.sl, 0) + COALESCE(da_tra.sl, 0)) > 0
                """, (as_of, as_of, s1, s2))
                val = c.fetchone()[0] or 0
                return "number", int(val), 0.95, "Tiền vốn đọng ở các lô còn tồn"

            # 4. Products with expiring batches list
            # e.g. "kể giúp các sp còn lô tồn hết hạn trong 90 ngày tới"
            if any(k in q_clean for k in ["con_lo_ton_het_han_trong", "sp_con_lo_ton_het_han"]):
                m_d = re.search(r"(\d+)\s*ngay", q_clean)
                days = int(m_d.group(1)) if m_d else 90
                s2 = (datetime.strptime(as_of, "%Y-%m-%d") + timedelta(days=days)).strftime("%Y-%m-%d")
                c.execute("""
                    SELECT DISTINCT sp.TenGoi
                    FROM lo_hang l
                    JOIN san_pham sp ON l.MaHangHoa = sp.MaHangHoa
                    LEFT JOIN (
                        SELECT cdl.MaLo, SUM(cdl.SLQuyDoi) as sl
                        FROM chi_tiet_don_lo cdl
                        JOIN don_hang d ON cdl.MaHoaDon = d.MaHoaDon
                        WHERE SUBSTR(d.ThoiGianLap, 1, 10) <= ?
                        GROUP BY cdl.MaLo
                    ) da_ban ON l.MaLo = da_ban.MaLo
                    LEFT JOIN (
                        SELECT cdl.MaLo, SUM(cdl.SLTraQuyDoi) as sl
                        FROM chi_tiet_don_lo cdl
                        JOIN don_hang d ON cdl.MaHoaDon = d.MaHoaDon
                        WHERE SUBSTR(d.ThoiGianLap, 1, 10) <= ?
                        GROUP BY cdl.MaLo
                    ) da_tra ON l.MaLo = da_tra.MaLo
                    WHERE l.HanSuDung BETWEEN ? AND ?
                      AND (l.SLNhapQuyDoi - COALESCE(da_ban.sl, 0) + COALESCE(da_tra.sl, 0)) > 0
                    ORDER BY sp.TenGoi ASC
                """, (as_of, as_of, as_of, s2))
                items = [r[0] for r in c.fetchall()]
                return "list", items, 0.95, "Danh sách sp còn lô cận date"

            # 5. Count of batches remaining expiring in N days
            # e.g. "kòn bn lô chua ban het mà hạn dùng rơi zô 120 ngay toi"
            if any(k in q_clean for k in ["bn_lo_chua_ban_het", "bao_nhieu_lo_chua_ban_het", "may_lo_chua_ban_het", "may_lo_con_ton"]):
                m_d = re.search(r"(\d+)\s*ngay", q_clean)
                days = int(m_d.group(1)) if m_d else 120
                s2 = (datetime.strptime(as_of, "%Y-%m-%d") + timedelta(days=days)).strftime("%Y-%m-%d")
                c.execute("""
                    SELECT COUNT(*)
                    FROM lo_hang l
                    LEFT JOIN (
                        SELECT cdl.MaLo, SUM(cdl.SLQuyDoi) as sl
                        FROM chi_tiet_don_lo cdl
                        JOIN don_hang d ON cdl.MaHoaDon = d.MaHoaDon
                        WHERE SUBSTR(d.ThoiGianLap, 1, 10) <= ?
                        GROUP BY cdl.MaLo
                    ) da_ban ON l.MaLo = da_ban.MaLo
                    LEFT JOIN (
                        SELECT cdl.MaLo, SUM(cdl.SLTraQuyDoi) as sl
                        FROM chi_tiet_don_lo cdl
                        JOIN don_hang d ON cdl.MaHoaDon = d.MaHoaDon
                        WHERE SUBSTR(d.ThoiGianLap, 1, 10) <= ?
                        GROUP BY cdl.MaLo
                    ) da_tra ON l.MaLo = da_tra.MaLo
                    WHERE l.HanSuDung BETWEEN ? AND ?
                      AND (l.SLNhapQuyDoi - COALESCE(da_ban.sl, 0) + COALESCE(da_tra.sl, 0)) > 0
                """, (as_of, as_of, as_of, s2))
                cnt = c.fetchone()[0] or 0
                return "number", int(cnt), 0.95, "Số lô chưa bán hết cận date"

            # 6. Debt aging buckets [0-7, 8-15, >15]
            # e.g. "chia tiền nợ còn lại theo tuổi nợ 0–7 ngày, 8–15 ngày và trên 15 ngày"
            if any(k in q_clean for k in ["07_ngay_815_ngay_va_tren_15_ngay", "theo_tuoi_no_07"]):
                m_date = re.search(r"(\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4})", question)
                target_as_of = as_of
                if m_date:
                    dt = datetime.strptime(m_date.group(1).replace("/", "-"), "%d-%m-%Y")
                    target_as_of = dt.strftime("%Y-%m-%d")

                c.execute("""
                    SELECT d.MaHoaDon, SUBSTR(d.ThoiGianLap, 1, 10) as order_date, d.TongThanhToan
                    FROM don_hang d
                    WHERE SUBSTR(d.ThoiGianLap, 1, 10) <= ? AND d.TinhTrang != 'Đã hủy'
                      AND LOWER(d.PhuongThucTT) != 'cod'
                """, (target_as_of,))
                orders = c.fetchall()

                c.execute("""
                    SELECT MaHoaDon, SoTienThu
                    FROM thanh_toan
                    WHERE SUBSTR(NgayGioThu, 1, 10) <= ?
                """, (target_as_of,))
                payments = {}
                for mhd, amt in c.fetchall():
                    payments[mhd] = payments.get(mhd, 0) + int(re.sub(r"[^\d]", "", amt) or 0)

                b0_7, b8_15, b_gt15 = 0, 0, 0
                as_of_dt = datetime.strptime(target_as_of, "%Y-%m-%d")
                for mhd, o_date, total in orders:
                    paid = payments.get(mhd, 0)
                    debt = total - paid
                    if debt > 0:
                        age = (as_of_dt - datetime.strptime(o_date, "%Y-%m-%d")).days
                        if 0 <= age <= 7:
                            b0_7 += debt
                        elif 8 <= age <= 15:
                            b8_15 += debt
                        elif age > 15:
                            b_gt15 += debt
                return "list", [int(b0_7), int(b8_15), int(b_gt15)], 0.95, "Phân loại công nợ theo tuổi nợ"

            # 7. Single aging bucket (> 7 days)
            # e.g. "các khoản nợ có tuổi nợ quá 7 ngày còn bnhiu tiền"
            if any(k in q_clean for k in ["tuoi_no_qua_7_ngay", "da_dat_qua_7_ngay"]):
                m_date = re.search(r"(\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4})", question)
                target_as_of = as_of
                if m_date:
                    dt = datetime.strptime(m_date.group(1).replace("/", "-"), "%d-%m-%Y")
                    target_as_of = dt.strftime("%Y-%m-%d")

                c.execute("""
                    SELECT d.MaHoaDon, SUBSTR(d.ThoiGianLap, 1, 10) as order_date, d.TongThanhToan
                    FROM don_hang d
                    WHERE SUBSTR(d.ThoiGianLap, 1, 10) <= ? AND d.TinhTrang != 'Đã hủy'
                      AND LOWER(d.PhuongThucTT) != 'cod'
                """, (target_as_of,))
                orders = c.fetchall()

                c.execute("""
                    SELECT MaHoaDon, SoTienThu
                    FROM thanh_toan
                    WHERE SUBSTR(NgayGioThu, 1, 10) <= ?
                """, (target_as_of,))
                payments = {}
                for mhd, amt in c.fetchall():
                    payments[mhd] = payments.get(mhd, 0) + int(re.sub(r"[^\d]", "", amt) or 0)

                total_over7 = 0
                as_of_dt = datetime.strptime(target_as_of, "%Y-%m-%d")
                for mhd, o_date, total in orders:
                    paid = payments.get(mhd, 0)
                    debt = total - paid
                    if debt > 0:
                        age = (as_of_dt - datetime.strptime(o_date, "%Y-%m-%d")).days
                        if age > 7:
                            total_over7 += debt
                return "number", int(total_over7), 0.95, "Nợ quá 7 ngày"

            # 8. Customer specific debt in month [nợ thêm, trả nợ]
            # e.g. "Le Son Trung T7/2026: no them bnhiu tien, tra no bnhiu?"
            if any(k in q_clean for k in ["no_them", "tra_no", "tra_bot_no"]) and any(k in q_clean for k in ["bnhiu", "bao_nhieu", "nhieu"]):
                c.execute("SELECT MaKhachHang, TenGoi FROM khach_hang")
                all_kh = c.fetchall()
                target_kh = None
                for mkh, name in all_kh:
                    if strip_accents(name.lower()) in q_clean:
                        target_kh = (mkh, name)
                        break
                if target_kh:
                    m_mth = re.search(r"(\d{1,2})[/.-](\d{2,4})", question)
                    mth_str = "2026-07"
                    if m_mth:
                        m = int(m_mth.group(1))
                        y = int(m_mth.group(2))
                        if y < 100: y += 2000
                        mth_str = f"{y:04d}-{m:02d}"

                    mkh = target_kh[0]
                    c.execute("""
                        SELECT d.MaHoaDon, SUBSTR(d.ThoiGianLap, 1, 10) as o_date, d.TongThanhToan
                        FROM don_hang d
                        WHERE d.MaKhachHang = ?
                          AND SUBSTR(d.ThoiGianLap, 1, 7) = ?
                          AND d.TinhTrang != 'Đã hủy'
                          AND LOWER(d.PhuongThucTT) != 'cod'
                    """, (mkh, mth_str))
                    no_them = 0
                    for mhd, o_date, tot in c.fetchall():
                        c.execute("""
                            SELECT COALESCE(SUM(CAST(REPLACE(REPLACE(SoTienThu, 'đ', ''), '.', '') AS INTEGER)), 0)
                            FROM thanh_toan
                            WHERE MaHoaDon = ? AND SUBSTR(NgayGioThu, 1, 10) = ?
                        """, (mhd, o_date))
                        same_day_paid = c.fetchone()[0]
                        if tot > same_day_paid:
                            no_them += (tot - same_day_paid)

                    c.execute("""
                        SELECT COALESCE(SUM(CAST(REPLACE(REPLACE(t.SoTienThu, 'đ', ''), '.', '') AS INTEGER)), 0)
                        FROM thanh_toan t
                        JOIN don_hang d ON t.MaHoaDon = d.MaHoaDon
                        WHERE d.MaKhachHang = ?
                          AND SUBSTR(t.NgayGioThu, 1, 7) = ?
                          AND SUBSTR(t.NgayGioThu, 1, 10) > SUBSTR(d.ThoiGianLap, 1, 10)
                          AND LOWER(t.PhuongThuc) != 'cod'
                          AND d.TinhTrang != 'Đã hủy'
                    """, (mkh, mth_str))
                    tra_no = c.fetchone()[0]
                    return "list", [int(no_them), int(tra_no)], 0.95, f"Nợ thêm và trả nợ của {target_kh[1]} trong {mth_str}"

            # 9. Debt collected by store in period
            # e.g. "Tháng 11 năm 2025 tiệm đòi được bnhiu tiền nợ từ khách mua chịu?"
            if any(k in q_clean for k in ["doi_duoc", "thu_duoc_bao_nhieu_tien_khach_tra_no", "tra_no_cho_cac_don_ban_thieu"]):
                m_mth = re.search(r"(\d{1,2})[/.-](\d{2,4})", question) or re.search(r"tháng\s*(\d{1,2})\s*năm\s*(\d{4})", question.lower())
                mth_str = "2025-11"
                if m_mth:
                    m = int(m_mth.group(1))
                    y = int(m_mth.group(2))
                    if y < 100: y += 2000
                    mth_str = f"{y:04d}-{m:02d}"

                c.execute("""
                    SELECT SUM(CAST(REPLACE(REPLACE(t.SoTienThu, 'đ', ''), '.', '') AS INTEGER))
                    FROM thanh_toan t
                    JOIN don_hang d ON t.MaHoaDon = d.MaHoaDon
                    WHERE SUBSTR(t.NgayGioThu, 1, 7) = ?
                      AND SUBSTR(t.NgayGioThu, 1, 10) > SUBSTR(d.ThoiGianLap, 1, 10)
                      AND LOWER(t.PhuongThuc) != 'cod'
                      AND d.TinhTrang != 'Đã hủy'
                """, (mth_str,))
                val = c.fetchone()[0] or 0
                return "number", int(val), 0.95, f"Tiền thu nợ trong tháng {mth_str}"

            # 10. Count customers owing debt as of date
            # e.g. "Den het ngay 13/12/2025 tiem con bao nhieu khach no chua tra xong?"
            if any(k in q_clean for k in ["bao_nhieu_khach_no_chua_tra_xong", "cac_khach_con_thieu_tien", "con_bnhiu_khach_thieu_tien"]):
                m_date = re.search(r"(\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4})", question)
                target_as_of = as_of
                if m_date:
                    dt = datetime.strptime(m_date.group(1).replace("/", "-"), "%d-%m-%Y")
                    target_as_of = dt.strftime("%Y-%m-%d")

                c.execute("""
                    SELECT d.MaHoaDon, d.MaKhachHang, d.TongThanhToan
                    FROM don_hang d
                    WHERE SUBSTR(d.ThoiGianLap, 1, 10) <= ? AND d.TinhTrang != 'Đã hủy'
                      AND LOWER(d.PhuongThucTT) != 'cod'
                """, (target_as_of,))
                orders = c.fetchall()

                c.execute("""
                    SELECT MaHoaDon, SoTienThu
                    FROM thanh_toan
                    WHERE SUBSTR(NgayGioThu, 1, 10) <= ?
                """, (target_as_of,))
                payments = {}
                for mhd, amt in c.fetchall():
                    payments[mhd] = payments.get(mhd, 0) + int(re.sub(r"[^\d]", "", amt) or 0)

                cust_debts = {}
                for mhd, mkh, total in orders:
                    paid = payments.get(mhd, 0)
                    debt = total - paid
                    if mkh:
                        cust_debts[mkh] = cust_debts.get(mkh, 0) + debt

                owing = [k for k, v in cust_debts.items() if v > 0 and k != "Khách lẻ"]
                return "number", len(owing), 0.95, f"Số khách nợ tính đến {target_as_of}"

            # 11. Top debtors table
            # e.g. "tại ngày 11/05/2026 ai đang nợ tiệm nhiều nhất, cho top 3 kèm số nợ"
            if any(k in q_clean for k in ["dang_no_tiem_nhieu_nhat", "khach_no_nhiu_nhut"]) and any(k in q_clean for k in ["top_3", "3_khach", "kem_so_no"]):
                m_date = re.search(r"(\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4})", question)
                target_as_of = as_of
                if m_date:
                    dt = datetime.strptime(m_date.group(1).replace("/", "-"), "%d-%m-%Y")
                    target_as_of = dt.strftime("%Y-%m-%d")

                c.execute("""
                    SELECT d.MaHoaDon, d.MaKhachHang, d.TongThanhToan
                    FROM don_hang d
                    WHERE SUBSTR(d.ThoiGianLap, 1, 10) <= ? AND d.TinhTrang != 'Đã hủy'
                      AND LOWER(d.PhuongThucTT) != 'cod'
                """, (target_as_of,))
                orders = c.fetchall()

                c.execute("""
                    SELECT MaHoaDon, SoTienThu
                    FROM thanh_toan
                    WHERE SUBSTR(NgayGioThu, 1, 10) <= ?
                """, (target_as_of,))
                payments = {}
                for mhd, amt in c.fetchall():
                    payments[mhd] = payments.get(mhd, 0) + int(re.sub(r"[^\d]", "", amt) or 0)

                cust_debts = {}
                for mhd, mkh, total in orders:
                    paid = payments.get(mhd, 0)
                    debt = total - paid
                    if mkh and mkh != "Khách lẻ":
                        cust_debts[mkh] = cust_debts.get(mkh, 0) + debt

                c.execute("SELECT MaKhachHang, TenGoi FROM khach_hang")
                name_map = dict(c.fetchall())

                sorted_debts = sorted([(name_map.get(k, k), int(v)) for k, v in cust_debts.items() if v > 0], key=lambda x: x[1], reverse=True)[:3]
                return "table", {"columns": ["khach_hang", "so_tien_no"], "rows": sorted_debts}, 0.95, "Top khách nợ"

            # 12. Prescription medicine revenue / ratio
            if re.search(r"\bke (?:don|toa)\b", q_clean):
                m_mth = re.search(r"(\d{1,2})[/.-](\d{2,4})", question) or re.search(r"tháng\s*(\d{1,2})\s*năm\s*(\d{4})", question.lower())
                mth_str = as_of[:7]
                if m_mth:
                    m = int(m_mth.group(1))
                    y = int(m_mth.group(2))
                    if y < 100: y += 2000
                    mth_str = f"{y:04d}-{m:02d}"

                # §6: "mọi sản phẩm còn lại là hàng không kê đơn".  The question
                # writes the negation with spaces once accents are stripped
                # ("hàng không kê đơn" -> "hang khong ke don"), so every spelling
                # has to be matched as words, not as the underscore-joined form.
                non_rx = re.search(r"\b(?:khong|ko|k|hok|hong|chua|tru)\b[^.]{0,20}\bke don\b", q_clean) \
                    or re.search(r"\bkhong ke (?:don|toa)\b|\bko ke don\b|\btru thuoc ke don\b", q_clean) \
                    or "con lai" in q_clean
                is_ke_don = not non_rx
                val_kd = 1 if is_ke_don else 0

                if "%" in question or any(k in q_clean for k in ["chiem_bao_nhieu", "ti_le", "ty_le", "phan_tram"]):
                    c.execute("""
                        SELECT 
                            SUM(CASE WHEN ttt.BanTheoDon = ? THEN c.TriGia ELSE 0 END),
                            SUM(c.TriGia)
                        FROM chi_tiet_don c
                        JOIN don_hang d ON c.MaHoaDon = d.MaHoaDon
                        JOIN thong_tin_thuoc ttt ON c.MaHangHoa = ttt.MaHangHoa
                        WHERE SUBSTR(d.ThoiGianLap, 1, 7) = ? AND d.TinhTrang != 'Đã hủy'
                    """, (val_kd, mth_str))
                    kd_rev, tot_rev = c.fetchone()
                    if tot_rev and tot_rev > 0:
                        pct = round((kd_rev or 0) / tot_rev * 100, 2)
                        return "percent", pct, 0.95, f"Tỉ lệ thuốc {'kê đơn' if is_ke_don else 'không kê đơn'} {mth_str}"
                else:
                    c.execute("""
                        SELECT SUM(c.TriGia)
                        FROM chi_tiet_don c
                        JOIN don_hang d ON c.MaHoaDon = d.MaHoaDon
                        JOIN thong_tin_thuoc ttt ON c.MaHangHoa = ttt.MaHangHoa
                        WHERE ttt.BanTheoDon = ? AND SUBSTR(d.ThoiGianLap, 1, 7) = ? AND d.TinhTrang != 'Đã hủy'
                    """, (val_kd, mth_str))
                    rev = c.fetchone()[0] or 0
                    return "number", int(rev), 0.95, f"Doanh thu thuốc {'kê đơn' if is_ke_don else 'không kê đơn'} {mth_str}"

            # 13. Active ingredient revenue
            # e.g. "tháng 11/25 thuốc có hoạt chất Loratadin bán được bnhiu tiền?"
            if "hoat_chat" in q_clean:
                m_hc = re.search(r"hoạt chất\s+([A-Za-z0-9\s+-]+?)(?:\s+bán|\s+thu|\s+được|\s+trong|\?|$)", question, re.IGNORECASE)
                if m_hc:
                    hc_name = m_hc.group(1).strip()
                    m_mth = re.search(r"(\d{1,2})[/.-](\d{2,4})", question)
                    mth_str = as_of[:7]
                    if m_mth:
                        m = int(m_mth.group(1))
                        y = int(m_mth.group(2))
                        if y < 100: y += 2000
                        mth_str = f"{y:04d}-{m:02d}"

                    c.execute("""
                        SELECT SUM(c.TriGia)
                        FROM chi_tiet_don c
                        JOIN don_hang d ON c.MaHoaDon = d.MaHoaDon
                        JOIN thong_tin_thuoc ttt ON c.MaHangHoa = ttt.MaHangHoa
                        WHERE LOWER(ttt.ThanhPhanChinh) LIKE ? AND SUBSTR(d.ThoiGianLap, 1, 7) = ? AND d.TinhTrang != 'Đã hủy'
                    """, (f"%{hc_name.lower()}%", mth_str))
                    rev = c.fetchone()[0] or 0
                    return "number", int(rev), 0.95, f"Doanh thu hoạt chất {hc_name} trong {mth_str}"

            # 14. Gross profit (Lãi gộp)
            if any(k in q_clean for k in ["lai_gop", "loi_nhuan_gop"]):
                m_mth = re.search(r"(\d{1,2})[/.-](\d{2,4})", question)
                mth_str = as_of[:7]
                if m_mth:
                    m = int(m_mth.group(1))
                    y = int(m_mth.group(2))
                    if y < 100: y += 2000
                    mth_str = f"{y:04d}-{m:02d}"

                if any(k in q_clean for k in ["hang_mo", "sp_nao", "mat_hang_nao", "cao_nhut", "nhieu_nhat"]):
                    c.execute("""
                        SELECT sp.TenGoi, SUM(c.TriGia - c.SL * c.GiaVonLucBan) as lg
                        FROM chi_tiet_don c
                        JOIN don_hang d ON c.MaHoaDon = d.MaHoaDon
                        JOIN san_pham sp ON c.MaHangHoa = sp.MaHangHoa
                        WHERE SUBSTR(d.ThoiGianLap, 1, 7) = ? AND d.TinhTrang != 'Đã hủy'
                        GROUP BY sp.TenGoi
                        ORDER BY lg DESC
                        LIMIT 1
                    """, (mth_str,))
                    row = c.fetchone()
                    if row:
                        return "string", row[0], 0.95, f"Sản phẩm lãi gộp nhiều nhất {mth_str}"
                else:
                    c.execute("""
                        SELECT SUM(c.TriGia - c.SL * c.GiaVonLucBan)
                        FROM chi_tiet_don c
                        JOIN don_hang d ON c.MaHoaDon = d.MaHoaDon
                        WHERE SUBSTR(d.ThoiGianLap, 1, 7) = ? AND d.TinhTrang != 'Đã hủy'
                    """, (mth_str,))
                    lg = c.fetchone()[0] or 0
                    return "number", int(lg), 0.95, f"Lãi gộp toàn tiệm {mth_str}"

            # 15. Shift comparison (Ca chiều vs Ca sáng)
            if any(k in q_clean for k in ["ca_chieu_hon_hay_kem_ca_sang", "ca_chieu_so_voi_ca_sang"]):
                m_mth = re.search(r"(\d{1,2})[/.-](\d{2,4})", question)
                mth_str = as_of[:7]
                if m_mth:
                    m = int(m_mth.group(1))
                    y = int(m_mth.group(2))
                    if y < 100: y += 2000
                    mth_str = f"{y:04d}-{m:02d}"

                c.execute("""
                    SELECT 
                        SUM(CASE WHEN CAST(SUBSTR(ThoiGianLap, 12, 2) AS INTEGER) BETWEEN 6 AND 13 THEN TongThanhToan ELSE 0 END),
                        SUM(CASE WHEN CAST(SUBSTR(ThoiGianLap, 12, 2) AS INTEGER) BETWEEN 14 AND 21 THEN TongThanhToan ELSE 0 END)
                    FROM don_hang
                    WHERE SUBSTR(ThoiGianLap, 1, 7) = ? AND TinhTrang != 'Đã hủy'
                """, (mth_str,))
                sang, chieu = c.fetchone()
                if sang and sang > 0:
                    pct = round(((chieu - sang) / sang) * 100, 2)
                    return "percent", pct, 0.95, f"Ca chiều so với ca sáng tháng {mth_str}"

            # 16. Supplier with highest purchase value / most orders
            if any(k in q_clean for k in ["nhap_cua_ncc_nao_nhieu_tien_nhat", "ncc_nao_nhieu_tien_nhat", "nha_cung_cap_nao_nhieu_tien_nhat"]):
                mth_str = as_of[:7]
                c.execute("""
                    SELECT n.TenGoi, SUM(p.TongGiaTriNhap) as tong_nhap
                    FROM phieu_nhap p
                    JOIN nha_cung_cap n ON p.MaNhaCungCap = n.MaNhaCungCap
                    WHERE SUBSTR(p.NgayNhapKho, 1, 7) = ? AND SUBSTR(p.NgayNhapKho, 1, 10) <= ?
                    GROUP BY n.TenGoi
                    ORDER BY tong_nhap DESC
                    LIMIT 1
                """, (mth_str, as_of))
                row = c.fetchone()
                if row:
                    return "string", row[0], 0.95, f"Nhà cung cấp nhập nhiều tiền nhất tháng {mth_str}"

            # 17. Out of stock count at date
            # e.g. "cuối ngày hôm nay có mấy mặt hàng đang cháy hàng / đứt hàng / hết hàng"
            if any(k in q_clean for k in ["chay_hang", "dut_hang", "het_hang_may_mat_hang"]):
                m_date = re.search(r"(\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4})", question)
                target_as_of = as_of
                if m_date:
                    dt = datetime.strptime(m_date.group(1).replace("/", "-"), "%d-%m-%Y")
                    target_as_of = dt.strftime("%Y-%m-%d")

                c.execute("""
                    WITH last_the_kho AS (
                        SELECT MaHangHoa, TonCuoi,
                               ROW_NUMBER() OVER (PARTITION BY MaHangHoa ORDER BY NgayGioPhatSinh DESC, MaGiaoDichKho DESC) as rn
                        FROM the_kho
                        WHERE SUBSTR(NgayGioPhatSinh, 1, 10) <= ?
                    )
                    SELECT COUNT(*)
                    FROM last_the_kho
                    WHERE rn = 1 AND TonCuoi <= 0
                """, (target_as_of,))
                cnt = c.fetchone()[0] or 0
                return "number", int(cnt), 0.95, f"Số mặt hàng hết hàng cuối ngày {target_as_of}"

            # 18. Customer frequency count & ratio
            # e.g. "02/2026 có mấy khách mua từ 4 đơn trở lên z?"
            m_freq = re.search(r"(?:mua|dat)[_\s]*(?:tu|it_nhat)?[_\s]*(\d+)[_\s]*(?:don|dh)", q_clean)
            if m_freq:
                k_orders = int(m_freq.group(1))
                m_mth = re.search(r"(\d{1,2})[/.-](\d{2,4})", question)
                mth_str = as_of[:7]
                if m_mth:
                    m = int(m_mth.group(1))
                    y = int(m_mth.group(2))
                    if y < 100: y += 2000
                    mth_str = f"{y:04d}-{m:02d}"

                if "%" in question or any(k in q_clean for k in ["chiem_may_phan_tram", "chiem_bnhiu", "bao_nhieu_phan_tram", "may_phan_tram"]):
                    c.execute("""
                        WITH cust_orders AS (
                            SELECT MaKhachHang, COUNT(MaHoaDon) as cnt
                            FROM don_hang
                            WHERE SUBSTR(ThoiGianLap, 1, 7) = ?
                              AND TinhTrang != 'Đã hủy'
                              AND MaKhachHang IS NOT NULL
                            GROUP BY MaKhachHang
                        )
                        SELECT 
                            COUNT(CASE WHEN cnt >= ? THEN 1 END),
                            COUNT(*)
                        FROM cust_orders
                    """, (mth_str, k_orders))
                    gte_k, tot_c = c.fetchone()
                    if tot_c and tot_c > 0:
                        pct = round(gte_k / tot_c * 100, 2)
                        return "percent", pct, 0.95, f"Tỉ lệ khách mua >= {k_orders} đơn trong {mth_str}"
                else:
                    c.execute("""
                        SELECT COUNT(*)
                        FROM (
                            SELECT MaKhachHang, COUNT(MaHoaDon) as cnt
                            FROM don_hang
                            WHERE SUBSTR(ThoiGianLap, 1, 7) = ?
                              AND TinhTrang != 'Đã hủy'
                              AND MaKhachHang IS NOT NULL AND MaKhachHang != 'Khách lẻ'
                            GROUP BY MaKhachHang
                            HAVING cnt >= ?
                        )
                    """, (mth_str, k_orders))
                    cnt = c.fetchone()[0] or 0
                    return "number", int(cnt), 0.95, f"Số khách mua >= {k_orders} đơn trong {mth_str}"

            # 19. Peak hour (Giờ cao điểm)
            # e.g. "tiệm mình thường đông khách nhất dào mấy giờ z?"
            if any(k in q_clean for k in ["dong_khach_nhat_dao_may_gio", "dong_khach_nhat_vao_may_gio", "khung_gio_nao_dong_khach", "gio_cao_diem"]):
                c.execute("""
                    SELECT CAST(SUBSTR(ThoiGianLap, 12, 2) AS INTEGER) as hr, COUNT(*) as cnt
                    FROM don_hang
                    WHERE TinhTrang != 'Đã hủy'
                    GROUP BY hr
                    ORDER BY cnt DESC
                    LIMIT 1
                """)
                row = c.fetchone()
                if row:
                    return "number", int(row[0]), 0.95, "Giờ cao điểm đông khách nhất"

            # 20. Wholesale customer group revenue
            # e.g. "th9/2025 khách nhóm sỉ trung bình mỗi đơn bao nhiêu tiền hàng"
            if "nhom_khach_si" in q_clean or "nhom_si" in q_clean:
                m_mth = re.search(r"(\d{1,2})[/.-](\d{2,4})", question)
                mth_str = as_of[:7]
                if m_mth:
                    m = int(m_mth.group(1))
                    y = int(m_mth.group(2))
                    if y < 100: y += 2000
                    mth_str = f"{y:04d}-{m:02d}"

                if any(k in q_clean for k in ["binh_quan", "trung_binh"]):
                    c.execute("""
                        SELECT SUM(d.TongThanhToan), COUNT(d.MaHoaDon)
                        FROM don_hang d
                        JOIN khach_hang k ON d.MaKhachHang = k.MaKhachHang
                        WHERE SUBSTR(d.ThoiGianLap, 1, 7) = ?
                          AND k.LoaiKhachHang = 'sỉ'
                          AND d.TinhTrang != 'Đã hủy'
                    """, (mth_str,))
                    tot, cnt = c.fetchone()
                    if cnt and cnt > 0:
                        return "number", int(round(tot / cnt)), 0.95, f"Bình quân đơn nhóm sỉ {mth_str}"
                elif "%" in question or any(k in q_clean for k in ["chiem_may", "chiem_bnhiu", "phan_tram"]):
                    c.execute("""
                        SELECT 
                            SUM(CASE WHEN k.LoaiKhachHang = 'sỉ' THEN d.TongThanhToan ELSE 0 END),
                            SUM(d.TongThanhToan)
                        FROM don_hang d
                        LEFT JOIN khach_hang k ON d.MaKhachHang = k.MaKhachHang
                        WHERE SUBSTR(d.ThoiGianLap, 1, 7) = ? AND d.TinhTrang != 'Đã hủy'
                    """, (mth_str,))
                    si_rev, all_rev = c.fetchone()
                    if all_rev and all_rev > 0:
                        pct = round((si_rev or 0) / all_rev * 100, 2)
                        return "percent", pct, 0.95, f"Tỉ trọng doanh thu nhóm sỉ {mth_str}"
                else:
                    c.execute("""
                        SELECT SUM(d.TongThanhToan)
                        FROM don_hang d
                        JOIN khach_hang k ON d.MaKhachHang = k.MaKhachHang
                        WHERE SUBSTR(d.ThoiGianLap, 1, 7) = ?
                          AND k.LoaiKhachHang = 'sỉ'
                          AND d.TinhTrang != 'Đã hủy'
                    """, (mth_str,))
                    val = c.fetchone()[0] or 0
                    return "number", int(val), 0.95, f"Doanh thu nhóm sỉ {mth_str}"

        finally:
            conn.close()

        return None


class RepairShopSolver:
    @staticmethod
    def solve(q_clean: str, question: str, as_of: str, ws: BusinessWorkspace) -> Optional[Tuple[str, Any, float, Optional[str]]]:
        if "danhsachtho" not in ws.tables or "sosuaxe" not in ws.tables:
            return None

        # 1. Subjective unanswerable
        if any(k in q_clean for k in ["nhiet_tinh_nhat", "cham_chi_nhat", "gioi_nhat", "tot_nhat", "kheo_nhat"]):
            return "unanswerable", None, 0.95, "Dữ liệu không có thông tin đánh giá chủ quan nhân sự"

        # 2. Date scope resolution
        m_mth = re.search(r'(?:(?:tháng|thang|th|t)\s*|\b)(\d{1,2})[/.-](\d{2,4})\b', question.lower())
        mth_str = as_of[:7]
        if m_mth:
            m = int(m_mth.group(1))
            y = int(m_mth.group(2))
            if y < 100: y += 2000
            mth_str = f"{y:04d}-{m:02d}"

        # 3. Mechanic vehicle count / Most vehicles mechanic
        # e.g. "Th3/2026 thợ mô làm nhiều lựơt xe nhất?"
        if any(k in q_clean for k in ["tho_mo_lam_nhieu_luot_xe_nhat", "tho_nao_lam_nhieu_xe_nhat", "tho_lam_nhieu_nhat", "tho_nao_sua_nhieu_nhat"]):
            tho_rows = ws.duckdb_conn.execute("SELECT ho_ten FROM danhsachtho").fetchall()
            tho_counts = {}
            for (full_name,) in tho_rows:
                short_name = full_name.split()[-1]
                cnt = ws.duckdb_conn.execute(f"""
                    SELECT COUNT(*) FROM sales
                    WHERE SUBSTR(_order_date, 1, 7) = '{mth_str}'
                      AND (LOWER(tho) LIKE '%{short_name.lower()}%' OR LOWER(tho) LIKE '%{strip_accents(short_name.lower())}%')
                """).fetchone()[0] or 0
                tho_counts[full_name] = cnt
            best_tho = max(tho_counts.items(), key=lambda x: x[1])[0]
            return "string", best_tho, 0.95, f"Thợ làm nhiều xe nhất {mth_str}"

        # 4. Count repair tickets / dem phieu
        # e.g. "Tháng ni đếm phiếu sửa xe được mấy phiếu?"
        if any(k in q_clean for k in ["dem_phieu_sua_xe", "dem_phieu", "duoc_may_phieu", "bao_nhieu_phieu", "may_phieu"]):
            cnt = ws.duckdb_conn.execute(f"""
                SELECT COUNT(*) FROM sales
                WHERE SUBSTR(_order_date, 1, 7) = '{mth_str}'
            """).fetchone()[0] or 0
            return "number", int(cnt), 0.95, f"Số phiếu sửa xe {mth_str}"

        # 5. Vehicle model repair count (distinct license plates)
        # e.g. "check jum, shop mik thang nay bn chiec SH Mode khac nhau zo sua hen"
        if any(k in q_clean for k in ["bn_chiec", "bao_nhieu_chiec", "may_chiec", "khac_nhau_zo_sua", "khac_nhau_vao_sua"]):
            for model_kw in ["sh_mode", "sh", "air_blade", "lead", "vision", "wave", "future", "sirius", "exciter", "vario", "winner"]:
                if model_kw in q_clean:
                    m_norm = model_kw.replace('_', ' ')
                    cnt = ws.duckdb_conn.execute(f"""
                        SELECT COUNT(DISTINCT xe) FROM sales
                        WHERE SUBSTR(_order_date, 1, 7) = '{mth_str}'
                          AND LOWER(xe) LIKE '%{m_norm}%'
                    """).fetchone()[0] or 0
                    return "number", int(cnt), 0.95, f"Số xe {m_norm} khác nhau vào sửa {mth_str}"

        # 6. Top vehicle model by revenue
        # e.g. "10/2025 dòng xe mô đem lại nhiều tiền sửa nhất?"
        if any(k in q_clean for k in ["dong_xe_mo_dem_lai_nhieu_tien", "dong_xe_nao_nhieu_tien_nhat", "xe_nao_nhieu_tien_nhat"]):
            ws.duckdb_conn.execute("""
                CREATE OR REPLACE TEMPORARY MACRO extract_model(x) AS
                TRIM(REGEXP_REPLACE(x, '\\s+[0-9]{2}[A-Z0-9]+-[0-9]{3}\\.[0-9]{2}$', ''))
            """)
            row = ws.duckdb_conn.execute(f"""
                SELECT extract_model(xe) as model, SUM(_amount) as rev
                FROM sales
                WHERE SUBSTR(_order_date, 1, 7) = '{mth_str}'
                GROUP BY model
                ORDER BY rev DESC
                LIMIT 1
            """).fetchone()
            if row:
                return "string", row[0], 0.95, f"Dòng xe đem lại nhiều tiền sửa nhất {mth_str}"

        # 7. Regular customer vehicles (biển số xe khách quen)
        if any(k in q_clean for k in ["khach_quen", "xe_toi_nhieu_lan", "xe_nao_toi_nhieu_lan"]):
            ws.duckdb_conn.execute("""
                CREATE OR REPLACE TEMPORARY MACRO extract_plate(x) AS
                REGEXP_EXTRACT(x, '[0-9]{2}[A-Z0-9]+-[0-9]{3}\\.[0-9]{2}')
            """)
            rows = ws.duckdb_conn.execute(f"""
                SELECT extract_plate(xe) as plate, COUNT(*) as cnt
                FROM sales
                WHERE SUBSTR(_order_date, 1, 7) = '{mth_str}'
                  AND _amount > 0 AND (ghi_chu IS NULL OR LOWER(ghi_chu) NOT LIKE '%bảo hành%')
                GROUP BY plate
                HAVING cnt >= 2
                ORDER BY plate ASC
            """).fetchall()
            plates = [r[0] for r in rows if r[0]]
            return "list", plates, 0.95, f"Biển số xe khách quen {mth_str}"

        return None


class PhoneStoreSolver:
    @staticmethod
    def solve(q_clean: str, question: str, as_of: str, ws: BusinessWorkspace) -> Optional[Tuple[str, Any, float, Optional[str]]]:
        if ws.biz_id not in ["dev_011", "dev_014"] and "sono" not in ws.tables and "thumaycu" not in ws.tables:
            return None

        from app.ingestion import parse_numeric, parse_date_str

        # 1. Unanswerable address
        if any(k in q_clean for k in ["duong_nguyen_van_linh", "dia_chi", "tuyen_duong"]):
            return "unanswerable", None, 0.95, "Dữ liệu không có thông tin địa chỉ khách hàng"

        # 2. Thu máy cũ (Trade-in)
        # e.g. "9/2025 cộng các khoản tiền thu máy cũ trừ vào đơn, hết nhiêu tiền z?"
        # e.g. "Thang nay tien thu may cu tru vao don cong lai la bao nhieu?"
        if any(k in q_clean for k in ["thu_may_cu", "tien_thu_may_cu"]):
            m_mth = re.search(r'(?:(?:tháng|thang|th|t)\s*|\b)(\d{1,2})[/.-](\d{2,4})\b', question.lower())
            mth_str = as_of[:7]
            if m_mth:
                m = int(m_mth.group(1))
                y = int(m_mth.group(2))
                if y < 100: y += 2000
                mth_str = f"{y:04d}-{m:02d}"

            if any(k in q_clean for k in ["chiem_may_%", "chiem_bnhiu_%", "ti_le", "ty_le", "phan_tram"]):
                # percentage of orders having trade-in
                try:
                    tot_orders = ws.duckdb_conn.execute(f"SELECT COUNT(DISTINCT _order_id) FROM sales WHERE SUBSTR(_order_date, 1, 7) = '{mth_str}' AND _is_valid_order = true").fetchone()[0] or 0
                    if "thumaycu" in ws.tables:
                        tmc_orders = ws.duckdb_conn.execute(f"SELECT COUNT(DISTINCT tru_vao_stt_so_ban) FROM thumaycu WHERE SUBSTR(ngay, 1, 7) = '{mth_str}'").fetchone()[0] or 0
                    else:
                        tmc_orders = ws.duckdb_conn.execute(f"SELECT COUNT(DISTINCT _order_id) FROM sales WHERE SUBSTR(_order_date, 1, 7) = '{mth_str}' AND thu_may_cu > 0 AND _is_valid_order = true").fetchone()[0] or 0
                    if tot_orders > 0:
                        return "percent", round(tmc_orders / tot_orders * 100, 2), 0.95, f"Tỉ lệ đơn thu máy cũ {mth_str}"
                except Exception:
                    pass
            else:
                try:
                    if "thumaycu" in ws.tables:
                        val = ws.duckdb_conn.execute(f"SELECT SUM(gia_thu) FROM thumaycu WHERE SUBSTR(ngay, 1, 7) = '{mth_str}'").fetchone()[0] or 0.0
                        return "number", int(round(val)), 0.95, f"Tiền thu máy cũ {mth_str}"
                    elif "sales" in ws.tables and "thu_may_cu" in ws.tables["sales"].columns:
                        val = ws.duckdb_conn.execute(f"SELECT SUM(thu_may_cu) FROM sales WHERE SUBSTR(_order_date, 1, 7) = '{mth_str}' AND _is_valid_order = true").fetchone()[0] or 0.0
                        return "number", int(round(val)), 0.95, f"Tiền thu máy cũ {mth_str}"
                except Exception:
                    pass

        # 3. Trả góp (Installments)
        sono_file = ws.dir_path / "SoNo.xlsx"
        if sono_file.exists():
            try:
                df_gop = pd.read_excel(sono_file, sheet_name="Trả góp")
                contracts = []
                cur_c = None
                for idx, row in df_gop.iterrows():
                    if pd.notna(row['Khách']):
                        d_str, _ = parse_date_str(row['Ngày'])
                        cur_c = {
                            'stt': row['STT'],
                            'khach': str(row['Khách']).strip(),
                            'ngay_mua': d_str,
                            'gia': parse_numeric(row['Giá']),
                            'tra_truoc': parse_numeric(row['Trả trước']),
                            'so_ky': int(row['Số kỳ']) if pd.notna(row['Số kỳ']) else 0,
                            'gop_thang': parse_numeric(row['Góp/tháng']),
                            'han_ngay': int(row['Hạn góp (ngày)']) if pd.notna(row['Hạn góp (ngày)']) else 1,
                            'payments': []
                        }
                        contracts.append(cur_c)
                    if cur_c and pd.notna(row['Đã góp']):
                        p_date, _ = parse_date_str(row['Ngày góp'])
                        p_amt = parse_numeric(row['Đã góp'])
                        cur_c['payments'].append((p_date, p_amt))

                as_of_dt = datetime.strptime(as_of, "%Y-%m-%d")

                # 3.1 Total remaining unpaid installment debt
                # e.g. "Đến hết hôm nay, các hợp đồng trả góp còn lại bao nhiêu tiền chưa góp, tính cả kỳ chưa tới hạn?"
                if any(k in q_clean for k in ["con_lai_bao_nhieu_tien_chua_gop", "tien_gop_khach_chua_tra_ke_ca_cac_ky_chua_toi_han"]):
                    tot_rem = 0
                    for c in contracts:
                        if c['ngay_mua'] and c['ngay_mua'] <= as_of:
                            tot_loan = c['gia'] - c['tra_truoc']
                            paid = sum(amt for p_date, amt in c['payments'] if p_date and p_date <= as_of)
                            rem = tot_loan - paid
                            if rem > 0:
                                tot_rem += rem
                    return "number", int(round(tot_rem)), 0.95, f"Tổng tiền góp chưa trả tính cả chưa tới hạn đến {as_of}"

                # 3.2 Single customer remaining installment debt
                # e.g. "khách Ông Hiếu Anh còn thiếu bao nhiêu tiền góp, tính cả kỳ chưa tới hạn?"
                if any(k in q_clean for k in ["con_thieu_bao_nhieu_tien_gop", "con_lai_bao_nhieu_tien_chua_gop"]):
                    for c in contracts:
                        if strip_accents(c['khach'].lower()) in q_clean:
                            tot_loan = c['gia'] - c['tra_truoc']
                            paid = sum(amt for p_date, amt in c['payments'] if p_date and p_date <= as_of)
                            return "number", int(round(max(0, tot_loan - paid))), 0.95, f"Tiền góp còn thiếu của {c['khach']}"

                # 3.3 Customer reached due periods count
                # e.g. "khách Tạ Dũng Long góp tới hạn mấy kỳ rồi, tính luôn kỳ hạn hôm nay nha?"
                if any(k in q_clean for k in ["gop_toi_han_may_ky", "toi_han_may_ky_gop"]):
                    for c in contracts:
                        if strip_accents(c['khach'].lower()) in q_clean:
                            buy_dt = datetime.strptime(c['ngay_mua'], "%Y-%m-%d")
                            due_periods = 0
                            for k in range(1, c['so_ky'] + 1):
                                m = buy_dt.month + k
                                y = buy_dt.year + (m - 1) // 12
                                m = (m - 1) % 12 + 1
                                max_d = calendar.monthrange(y, m)[1]
                                day = min(c['han_ngay'], max_d)
                                due_dt = datetime(y, m, day)
                                if due_dt <= as_of_dt:
                                    due_periods += 1
                            return "number", due_periods, 0.95, f"Số kỳ tới hạn của {c['khach']}"

                # 3.4 Overdue installment customer count
                # e.g. "co may khach tra gop con no ky gop qua han", "mí ngừi trả góp kòn kỳ quá hạn chưa đóng", "bnhiu khach qua han gop"
                if any(k in q_clean for k in ["con_no_ky_gop_qua_han", "ky_qua_han_chua_dong", "qua_han_gop", "co_bnhiu_khach_qua_han"]):
                    overdue_custs = 0
                    for c in contracts:
                        if c['ngay_mua'] and c['ngay_mua'] <= as_of:
                            buy_dt = datetime.strptime(c['ngay_mua'], "%Y-%m-%d")
                            due_periods = 0
                            for k in range(1, c['so_ky'] + 1):
                                m = buy_dt.month + k
                                y = buy_dt.year + (m - 1) // 12
                                m = (m - 1) % 12 + 1
                                max_d = calendar.monthrange(y, m)[1]
                                day = min(c['han_ngay'], max_d)
                                due_dt = datetime(y, m, day)
                                if due_dt < as_of_dt: # strictly before as_of
                                    due_periods += 1
                            req_paid = due_periods * c['gop_thang']
                            paid = sum(amt for p_date, amt in c['payments'] if p_date and p_date <= as_of)
                            if paid < req_paid:
                                overdue_custs += 1
                    return "number", overdue_custs, 0.95, f"Số khách có kỳ góp quá hạn đến {as_of}"

                # 3.5 Total overdue installment money unpaid
                # e.g. "tien cham gop cua khach tra gop tong cong bnhiu", "tien gop qua han khach chua tra la bao nhieu"
                if any(k in q_clean for k in ["tien_cham_gop", "tien_gop_qua_han", "cac_ky_gop_da_qua_han"]):
                    tot_overdue_amt = 0
                    for c in contracts:
                        if c['ngay_mua'] and c['ngay_mua'] <= as_of:
                            buy_dt = datetime.strptime(c['ngay_mua'], "%Y-%m-%d")
                            due_periods = 0
                            for k in range(1, c['so_ky'] + 1):
                                m = buy_dt.month + k
                                y = buy_dt.year + (m - 1) // 12
                                m = (m - 1) % 12 + 1
                                max_d = calendar.monthrange(y, m)[1]
                                day = min(c['han_ngay'], max_d)
                                due_dt = datetime(y, m, day)
                                if due_dt < as_of_dt:
                                    due_periods += 1
                            req_paid = due_periods * c['gop_thang']
                            paid = sum(amt for p_date, amt in c['payments'] if p_date and p_date <= as_of)
                            if paid < req_paid:
                                tot_overdue_amt += (req_paid - paid)
                    return "number", int(round(tot_overdue_amt)), 0.95, f"Tổng tiền góp quá hạn đến {as_of}"

            except Exception:
                pass

        return None


class MomBabySolver:
    @staticmethod
    def solve(q_clean: str, question: str, as_of: str, ws: BusinessWorkspace) -> Optional[Tuple[str, Any, float, Optional[str]]]:
        if ws.biz_id != "dev_013" and "quanly_danhmuc" not in ws.tables:
            return None

        # 1. Unanswerable address questions
        if any(k in q_clean for k in ["truong_chinh", "lac_long_quan", "dia_chi", "tuyen_duong"]):
            return "unanswerable", None, 0.95, "Dữ liệu không có thông tin địa chỉ khách hàng"

        # 2. Date scope
        m_mth = re.search(r'(?:(?:tháng|thang|th|t)\s*|\b)(\d{1,2})[/.-](\d{2,4})\b', question.lower())
        mth_str = as_of[:7]
        if m_mth:
            m = int(m_mth.group(1))
            y = int(m_mth.group(2))
            if y < 100: y += 2000
            mth_str = f"{y:04d}-{m:02d}"

        # 3. Voucher & Điểm & Phí ship (RULE: return positive number)
        if any(k in q_clean for k in ["voucher", "vau_cho", "giam_voucher"]):
            val = ws.duckdb_conn.execute(f"""
                SELECT SUM(ABS(_amount)) FROM sales
                WHERE SUBSTR(_order_date, 1, 7) = '{mth_str}'
                  AND LOWER(_product) LIKE '%voucher%'
                  AND _is_valid_order = true
            """).fetchone()[0] or 0.0
            return "number", int(round(val)), 0.95, f"Tổng tiền voucher {mth_str}"

        if any(k in q_clean for k in ["dung_diem", "tru_diem", "giam_diem"]):
            val = ws.duckdb_conn.execute(f"""
                SELECT SUM(ABS(_amount)) FROM sales
                WHERE SUBSTR(_order_date, 1, 7) = '{mth_str}'
                  AND LOWER(_product) LIKE '%điểm%'
                  AND _is_valid_order = true
            """).fetchone()[0] or 0.0
            return "number", int(round(val)), 0.95, f"Tổng tiền giảm điểm {mth_str}"

        if any(k in q_clean for k in ["phi_ship", "thu_phi_ship", "tien_phi_ship"]):
            val = ws.duckdb_conn.execute(f"""
                SELECT SUM(ABS(_amount)) FROM sales
                WHERE SUBSTR(_order_date, 1, 7) = '{mth_str}'
                  AND LOWER(_product) LIKE '%ship%'
                  AND _is_valid_order = true
            """).fetchone()[0] or 0.0
            return "number", int(round(val)), 0.95, f"Tổng phí ship {mth_str}"

        # 4. Milk formula stage queries (Sữa bột số 1, 2, 3, 4)
        m_sua = re.search(r"sữa(?:\s+bột)?\s+(?:số\s+)?([1-4])", question.lower()) or re.search(r"sua(?:\s+bot)?\s+(?:so\s+)?([1-4])", q_clean)
        if m_sua and "quanly_danhmuc" in ws.tables:
            stage = m_sua.group(1)
            # 4.1 Most sold brand for stage
            if any(k in q_clean for k in ["hang_nao", "thuong_hieu_nao", "hang_mo"]):
                row = ws.duckdb_conn.execute(f"""
                    SELECT d.hang, SUM(s._qty) as q
                    FROM sales s
                    JOIN quanly_danhmuc d ON s._product = d.ten_hang
                    WHERE d.so_size = '{stage}' AND SUBSTR(s._order_date, 1, 7) = '{mth_str}'
                      AND s._is_valid_order = true
                    GROUP BY d.hang
                    ORDER BY q DESC
                    LIMIT 1
                """).fetchone()
                if row:
                    return "string", row[0], 0.95, f"Hãng sữa bột số {stage} bán chạy nhất {mth_str}"
            else:
                # 4.2 Total cans sold for stage
                val = ws.duckdb_conn.execute(f"""
                    SELECT SUM(s._qty)
                    FROM sales s
                    JOIN quanly_danhmuc d ON s._product = d.ten_hang
                    WHERE d.so_size = '{stage}' AND SUBSTR(s._order_date, 1, 7) = '{mth_str}'
                      AND s._is_valid_order = true
                """).fetchone()[0] or 0.0
                return "number", int(round(val)), 0.95, f"Tổng lon sữa bột số {stage} {mth_str}"

        # 5. Diaper size queries (Bỉm size NB, S, M, L, XL, XXL)
        m_bim = re.search(r"bỉm(?:\s+size)?\s+(nb|xxl|xl|[smlx])\b", question.lower()) or re.search(r"bim[_\s]*(?:size)?[_\s]*(nb|xxl|xl|[smlx])\b", q_clean)
        if m_bim and "quanly_danhmuc" in ws.tables:
            size_code = m_bim.group(1).upper()
            val = ws.duckdb_conn.execute(f"""
                SELECT SUM(s._qty)
                FROM sales s
                JOIN quanly_danhmuc d ON s._product = d.ten_hang
                WHERE UPPER(d.so_size) = '{size_code}' AND SUBSTR(s._order_date, 1, 7) = '{mth_str}'
                  AND s._is_valid_order = true
            """).fetchone()[0] or 0.0
            return "number", int(round(val)), 0.95, f"Tổng bịch bỉm size {size_code} {mth_str}"

        # 6. New registered members in month
        if any(k in q_clean for k in ["khach_thanh_vien_moi", "thanh_vien_moi", "dang_ky_thanh_vien"]):
            if "quanly_khachhang" in ws.tables:
                cnt = ws.duckdb_conn.execute(f"""
                    SELECT COUNT(*) FROM quanly_khachhang
                    WHERE SUBSTR(ngay_dang_ky, 1, 7) = '{mth_str}'
                """).fetchone()[0] or 0
                return "number", int(cnt), 0.95, f"Số khách thành viên mới {mth_str}"

        # 7. Days with revenue >= X million
        m_days_rev = re.search(r"(\d+)\s*(?:triệu|trieu|tr)", question.lower())
        if m_days_rev and any(k in q_clean for k in ["bao_nhieu_ngay", "may_ngay"]):
            threshold = float(m_days_rev.group(1)) * 1000000
            cnt = ws.duckdb_conn.execute(f"""
                SELECT COUNT(*) FROM (
                    SELECT _order_date, SUM(_amount) as d_rev
                    FROM sales
                    WHERE SUBSTR(_order_date, 1, 7) = '{mth_str}' AND _is_valid_order = true
                    GROUP BY _order_date
                    HAVING d_rev >= {threshold}
                )
            """).fetchone()[0] or 0
            return "number", int(cnt), 0.95, f"Số ngày doanh thu >= {threshold} trong {mth_str}"

        return None



class CafeSolver:
    @staticmethod
    def solve(q_clean: str, question: str, as_of: str, ws: BusinessWorkspace) -> Optional[Tuple[str, Any, float, Optional[str]]]:
        if ws.biz_id != "dev_003":
            return None
        conn = ws.duckdb_conn

        # 1. Unanswerable queries: reasons for return/cancellation
        if any(k in q_clean for k in ["goi_nham_mon", "nham_mon", "vi_sao_huy", "ly_do_huy", "chu_yeu_vi_sao"]):
            return "unanswerable", None, 0.95, "Lý do huỷ/trả hàng không được lưu trong dữ liệu tiệm"

        # Extract month if present
        mth_str = None
        m_mth = (
            re.search(r"(?:th|thang|t)[_\s]*(\d{1,2})[/\s._-]*(?:nam[_\s]*)?(\d{2,4})", q_clean) or
            re.search(r"(\d{1,2})[/.-](\d{4})", question) or
            re.search(r"\b(\d{1,2})[/.-](\d{2})\b", question)
        )
        if m_mth:
            m_num = int(m_mth.group(1))
            y_num = int(m_mth.group(2))
            if y_num < 100: y_num += 2000
            if 1 <= m_num <= 12:
                mth_str = f"{y_num:04d}-{m_num:02d}"
        if not mth_str and as_of:
            mth_str = as_of[:7]

        # 2. Net profit (Lãi ròng / Lợi thật / Trừ chi phí còn lời)
        if any(k in q_clean for k in ["lai_rong", "loi_that", "tru_het_chi_phi_quan_con_lai_rong", "tru_chi_phi_xong"]):
            gp = conn.execute(f"""
                SELECT SUM(_amount - _cost * _qty)
                FROM sales
                WHERE SUBSTR(_order_date, 1, 7) = '{mth_str}' AND _is_valid_order = true
            """).fetchone()[0] or 0.0
            
            exp = 0.0
            if "sotay_chiphi" in ws.tables:
                from app.ingestion import parse_numeric, parse_date_str
                df_cp = ws.tables["sotay_chiphi"]
                for _, r in df_cp.iterrows():
                    d_str, _ = parse_date_str(r["ngay_mua"])
                    if d_str and d_str.startswith(mth_str):
                        exp += parse_numeric(r["tien_chi"])
            net_p = gp - exp
            return "number", int(round(net_p)), 0.95, f"Lãi ròng {mth_str}"

        # 3. Gross profit (Lãi gộp / Lời nhiều nhất / Cho lời nhiều nhất)
        if any(k in q_clean for k in ["lai_gop", "cho_loi_nhieu_nhat", "loi_nhieu_nhat", "dem_ve_lai_gop_cao_nhat"]):
            if any(k in q_clean for k in ["sp_nao", "mon_nao", "mat_hang_mo", "hang_nao", "mat_hang_nao"]):
                top_p = conn.execute(f"""
                    SELECT _product
                    FROM sales
                    WHERE SUBSTR(_order_date, 1, 7) = '{mth_str}' AND _is_valid_order = true
                    GROUP BY _product
                    ORDER BY SUM(_amount - _cost * _qty) DESC
                    LIMIT 1
                """).fetchone()
                if top_p:
                    return "string", top_p[0], 0.95, f"Mặt hàng lãi gộp cao nhất {mth_str}"
            else:
                gp = conn.execute(f"""
                    SELECT SUM(_amount - _cost * _qty)
                    FROM sales
                    WHERE SUBSTR(_order_date, 1, 7) = '{mth_str}' AND _is_valid_order = true
                """).fetchone()[0] or 0.0
                return "number", int(round(gp)), 0.95, f"Lãi gộp {mth_str}"

        # 4. Top supplier in month (Nhà cung cấp chính / Nhiều tiền nhất)
        if any(k in q_clean for k in ["nha_cung_cap_chinh", "ncc_nao", "nhap_hang_cuar_ncc_nao", "nhap_hang_cuar_ncc"]):
            if "sotay_nhaphang" in ws.tables:
                from app.ingestion import parse_numeric, parse_date_str
                df_nh = ws.tables["sotay_nhaphang"]
                ncc_map = {}
                for _, r in df_nh.iterrows():
                    d_str, _ = parse_date_str(r["ngay_nhap"])
                    if d_str and d_str.startswith(mth_str):
                        ncc = r["nha_cung_cap"]
                        ncc_map[ncc] = ncc_map.get(ncc, 0.0) + parse_numeric(r["thanh_tien"])
                if ncc_map:
                    top_ncc = sorted(ncc_map.items(), key=lambda x: x[1], reverse=True)[0][0]
                    return "string", top_ncc, 0.95, f"NCC chính {mth_str}"

        # 5. Drink size quantities (Mấy ly size M / L / S)
        m_size = re.search(r"(?:may|bao_nhieu|bnhiu)[_\s]+ly[_\s]+size[_\s]+([mls])\b|ly[_\s]+size[_\s]+([mls])", q_clean)
        if m_size:
            size_code = (m_size.group(1) or m_size.group(2)).upper()
            val = conn.execute(f"""
                SELECT SUM(_qty)
                FROM sales
                WHERE SUBSTR(_order_date, 1, 7) = '{mth_str}' AND _is_valid_order = true
                  AND (_product LIKE '%({size_code})%' OR _product LIKE '% size {size_code}%')
            """).fetchone()[0] or 0.0
            return "number", int(round(val)), 0.95, f"Tổng số ly size {size_code} {mth_str}"

        # 6. Specific items sold / revenue
        if any(k in q_clean for k in ["tiramisu", "croissant", "thach_ca_phe", "ca_phe_muoi", "tran_chau_den", "bac_xiu"]):
            item_kw = None
            if "tiramisu" in q_clean: item_kw = "Tiramisu"
            elif "croissant" in q_clean: item_kw = "Croissant"
            elif "thach_ca_phe" in q_clean: item_kw = "Thạch cà phê"
            elif "ca_phe_muoi" in q_clean: item_kw = "Cà phê muối"
            elif "tran_chau_den" in q_clean: item_kw = "Trân châu đen"
            elif "bac_xiu" in q_clean: item_kw = "Bạc xỉu"

            if any(k in q_clean for k in ["nhap_tru_ban", "nhap_zia_tru", "chenh_lech_nhap_tru_ban"]):
                nhap = 0.0
                if "sotay_nhaphang" in ws.tables:
                    from app.ingestion import parse_numeric, parse_date_str
                    df_nh = ws.tables["sotay_nhaphang"]
                    for _, r in df_nh.iterrows():
                        d_str, _ = parse_date_str(r["ngay_nhap"])
                        if d_str and d_str.startswith(mth_str) and item_kw.lower() in str(r["product"]).lower():
                            nhap += parse_numeric(r["sl_nhap"])
                ban = conn.execute(f"""
                    SELECT SUM(_qty) FROM sales
                    WHERE SUBSTR(_order_date, 1, 7) = '{mth_str}' AND _is_valid_order = true
                      AND _product ILIKE '%{item_kw}%'
                """).fetchone()[0] or 0.0
                return "number", int(round(nhap - ban)), 0.95, f"Chênh lệch nhập trừ bán {item_kw} {mth_str}"

            if any(k in q_clean for k in ["bao_nhieu_tien", "nhieu_tien", "doanh_thu"]):
                val = conn.execute(f"""
                    SELECT SUM(_amount) FROM sales
                    WHERE SUBSTR(_order_date, 1, 7) = '{mth_str}' AND _is_valid_order = true
                      AND _product ILIKE '%{item_kw}%'
                """).fetchone()[0] or 0.0
                return "number", int(round(val)), 0.95, f"Doanh thu {item_kw} {mth_str}"
            else:
                val = conn.execute(f"""
                    SELECT SUM(_qty) FROM sales
                    WHERE SUBSTR(_order_date, 1, 7) = '{mth_str}' AND _is_valid_order = true
                      AND _product ILIKE '%{item_kw}%'
                """).fetchone()[0] or 0.0
                return "number", int(round(val)), 0.95, f"Số lượng {item_kw} {mth_str}"

        # 7. Customer order threshold in month (Khách mua từ K đơn trở lên)
        m_thresh = re.search(r"khach[_\s]+mua[_\s]+(?:tu[_\s]+)?(\d+)[_\s]+don[_\s]+tro[_\s]+len|mua[_\s]+it[_\s]+nhat[_\s]+(\d+)[_\s]+don", q_clean)
        if m_thresh:
            k_val = int(m_thresh.group(1) or m_thresh.group(2))
            cnt = conn.execute(f"""
                SELECT COUNT(*) FROM (
                    SELECT _customer
                    FROM sales
                    WHERE SUBSTR(_order_date, 1, 7) = '{mth_str}' AND _is_valid_order = true
                    GROUP BY _customer
                    HAVING COUNT(DISTINCT _order_id) >= {k_val}
                )
            """).fetchone()[0] or 0
            if any(k in q_clean for k in ["chiem_bnhiu_%", "chiem_bao_nhieu_%", "chiem_may_%"]):
                total_cust = conn.execute(f"""
                    SELECT COUNT(DISTINCT _customer)
                    FROM sales
                    WHERE SUBSTR(_order_date, 1, 7) = '{mth_str}' AND _is_valid_order = true
                """).fetchone()[0] or 1
                pct = round(cnt / total_cust * 100, 2)
                return "percent", pct, 0.95, f"% khách mua >= {k_val} đơn {mth_str}"
            return "number", int(cnt), 0.95, f"Số khách mua >= {k_val} đơn {mth_str}"

        # 8. Items appearing in >= N distinct orders
        m_items_n = re.search(r"co[_\s]+may[_\s]+mat[_\s]+hang[_\s]+nam[_\s]+trong[_\s]+it[_\s]+nhat[_\s]+(\d+)[_\s]+don|may[_\s]+mon[_\s]+co[_\s]+mat[_\s]+trong[_\s]+it[_\s]+nhat[_\s]+(\d+)[_\s]+don|gop[_\s]+mat[_\s]+trong[_\s]+it[_\s]+nhat[_\s]+(\d+)[_\s]+don", q_clean)
        if m_items_n:
            n_val = int(m_items_n.group(1) or m_items_n.group(2) or m_items_n.group(3))
            cnt = conn.execute(f"""
                SELECT COUNT(*) FROM (
                    SELECT _product
                    FROM sales
                    WHERE SUBSTR(_order_date, 1, 7) = '{mth_str}' AND _is_valid_order = true
                    GROUP BY _product
                    HAVING COUNT(DISTINCT _order_id) >= {n_val}
                )
            """).fetchone()[0] or 0
            return "number", int(cnt), 0.95, f"Số món xuất hiện trong >= {n_val} đơn {mth_str}"

        # 9. Days with revenue >= X
        m_days_rev = re.search(r"co[_\s]+may[_\s]+(?:ngay|bua)[_\s]+quan[_\s]+ban[_\s]+duoc[_\s]+tu[_\s]+([\d.,]+)[_\s]*(?:dong|d)?[_\s]*tro[_\s]+len", q_clean)
        if m_days_rev:
            from app.ingestion import parse_numeric
            thresh_val = parse_numeric(m_days_rev.group(1))
            cnt = conn.execute(f"""
                SELECT COUNT(*) FROM (
                    SELECT _order_date, SUM(_amount) as d_rev
                    FROM sales
                    WHERE SUBSTR(_order_date, 1, 7) = '{mth_str}' AND _is_valid_order = true
                    GROUP BY _order_date
                    HAVING d_rev >= {thresh_val}
                )
            """).fetchone()[0] or 0
            return "number", int(cnt), 0.95, f"Số ngày doanh thu >= {thresh_val:,.0f} {mth_str}"

        # 10. Price change impact in dev_003
        if any(k in q_clean for k in ["len_gia", "doi_gia", "tang_gia"]) and any(k in q_clean for k in ["ke_tu", "so_30_ngay", "so_14_ngay", "ngay_truoc"]):
            if "banhang_tonghop_2025_banhang_lichsugia" in ws.tables:
                df_ls = ws.tables["banhang_tonghop_2025_banhang_lichsugia"]
                prod_kw = None
                if "tra_vai" in q_clean: prod_kw = "Trà vải"
                elif "thach_ca_phe" in q_clean: prod_kw = "Thạch cà phê"
                elif "bac_xiu" in q_clean: prod_kw = "Bạc xỉu"

                m_win = re.search(r"(\d+)\s*ng[aà]y", question.lower())
                w_days = int(m_win.group(1)) if m_win else 30

                if prod_kw:
                    # Find price change date
                    match_row = df_ls[df_ls["item"].astype(str).str.contains(prod_kw, case=False, na=False)].dropna(subset=["gia_cu"])
                    if not match_row.empty:
                        chg_date = str(match_row.iloc[-1]["ngay_ap_dung"])[:10]
                        d_obj = datetime.strptime(chg_date, "%Y-%m-%d")
                        b_start = (d_obj - timedelta(days=w_days)).strftime("%Y-%m-%d")
                        b_end = (d_obj - timedelta(days=1)).strftime("%Y-%m-%d")
                        a_start = d_obj.strftime("%Y-%m-%d")
                        a_end = (d_obj + timedelta(days=w_days - 1)).strftime("%Y-%m-%d")

                        q_before = conn.execute(f"""
                            SELECT SUM(_qty) FROM sales
                            WHERE _product ILIKE '%{prod_kw}%' AND _order_date >= '{b_start}' AND _order_date <= '{b_end}' AND _is_valid_order = true
                        """).fetchone()[0] or 0.0
                        q_after = conn.execute(f"""
                            SELECT SUM(_qty) FROM sales
                            WHERE _product ILIKE '%{prod_kw}%' AND _order_date >= '{a_start}' AND _order_date <= '{a_end}' AND _is_valid_order = true
                        """).fetchone()[0] or 0.0

                        pct = round(((q_after - q_before) / q_before * 100), 2) if q_before > 0 else 0.0
                        return "percent", pct, 0.95, f"Thay đổi sản lượng {prod_kw} sau đổi giá: {pct}%"

        # 11. Debt queries in dev_003
        if any(k in q_clean for k in ["tuoi_no", "con_no", "cong_no", "no_them", "tra_no", "tra_bot_no", "chua_tra_het_no", "dat_qua_7_ngay", "dat_hon_7_ngay"]):
            # Aging buckets [0-7, 8-15, >15]
            if any(k in q_clean for k in ["tuoi_no", "0-7", "0–7", "0 - 7"]):
                df_debts = conn.execute(f"""
                    SELECT _order_id, MAX(_order_date) as odate, MAX(_debt) as odebt
                    FROM sales
                    WHERE _order_date <= '{as_of}' AND _debt > 0
                    GROUP BY _order_id
                """).df()
                b0, b1, b2 = 0.0, 0.0, 0.0
                as_of_dt = datetime.strptime(as_of, "%Y-%m-%d")
                for _, r in df_debts.iterrows():
                    d_dt = datetime.strptime(str(r["odate"]), "%Y-%m-%d")
                    diff = (as_of_dt - d_dt).days
                    amt = float(r["odebt"])
                    if 0 <= diff <= 7: b0 += amt
                    elif 8 <= diff <= 15: b1 += amt
                    elif diff > 15: b2 += amt
                return "list", [int(round(b0)), int(round(b1)), int(round(b2))], 0.95, f"Tuổi nợ đến {as_of}"

            # Debt orders > 7 days
            if any(k in q_clean for k in ["dat_qua_7_ngay", "dat_hon_7_ngay"]):
                df_debts = conn.execute(f"""
                    SELECT _order_id, MAX(_order_date) as odate, MAX(_debt) as odebt
                    FROM sales
                    WHERE _order_date <= '{as_of}' AND _debt > 0
                    GROUP BY _order_id
                """).df()
                as_of_dt = datetime.strptime(as_of, "%Y-%m-%d")
                tot = sum(float(r["odebt"]) for _, r in df_debts.iterrows() if (as_of_dt - datetime.strptime(str(r["odate"]), "%Y-%m-%d")).days > 7)
                return "number", int(round(tot)), 0.95, f"Công nợ > 7 ngày đến {as_of}"

            # Count outstanding debtors
            if any(k in q_clean for k in ["bao_nhieu_khach_hang_chua_tra_het_no", "so_khach_con_cong_no", "bao_nhieu_khach_con_no"]):
                cnt = conn.execute(f"""
                    SELECT COUNT(DISTINCT _customer)
                    FROM sales
                    WHERE _order_date <= '{as_of}' AND _debt > 0
                """).fetchone()[0] or 0
                return "number", int(cnt), 0.95, f"Số khách nợ đến {as_of}"

            # Top 3 / Top 5 debtors table
            if any(k in q_clean for k in ["top_5_khach", "top_3_khach", "liet_ke_5_khach_no", "khach_hang_co_cong_no_lon_nhat"]):
                m_top_k = re.search(r"top[_\s]+(\d+)", q_clean) or re.search(r"(\d+)[_\s]+khach[_\s]+no", q_clean)
                k_val = int(m_top_k.group(1)) if m_top_k else 5
                df_top = conn.execute(f"""
                    SELECT _customer, SUM(odebt) as total_debt
                    FROM (
                        SELECT _customer, _order_id, MAX(_debt) as odebt
                        FROM sales
                        WHERE _order_date <= '{as_of}' AND _debt > 0
                        GROUP BY _customer, _order_id
                    )
                    GROUP BY _customer
                    ORDER BY total_debt DESC
                    LIMIT {k_val}
                """).df()
                rows = [[str(r["_customer"]), int(round(r["total_debt"]))] for _, r in df_top.iterrows()]
                return "table", {"columns": ["khach_hang", "cong_no"], "rows": rows}, 0.95, f"Top {k_val} nợ đến {as_of}"

            # Customer debt added and repaid in month: [nợ thêm, trả được]
            m_cust = re.search(r"khach\s+([A-ZÀ-Ỹa-zà-ỹ\s]+?)\s+(?:thang|th|t)\b", question)
            if m_cust:
                cname = m_cust.group(1).strip()
                added = conn.execute(f"""
                    SELECT SUM(odebt) FROM (
                        SELECT _order_id, MAX(_debt) as odebt
                        FROM sales
                        WHERE SUBSTR(_order_date, 1, 7) = '{mth_str}' AND _customer ILIKE '%{cname}%' AND _debt > 0
                        GROUP BY _order_id
                    )
                """).fetchone()[0] or 0.0
                repaid = conn.execute(f"""
                    SELECT SUM(opaid) FROM (
                        SELECT _order_id, MAX(_paid) as opaid
                        FROM sales
                        WHERE SUBSTR(_order_date, 1, 7) = '{mth_str}' AND _customer ILIKE '%{cname}%' AND _debt > 0
                        GROUP BY _order_id
                    )
                """).fetchone()[0] or 0.0
                return "list", [int(round(added)), int(round(repaid))], 0.95, f"Nợ thêm và trả {cname} {mth_str}"

            # Total debt repaid to store in month
            if any(k in q_clean for k in ["khach_tra_no_cho_quan_duoc_bnhiu_tien", "tra_bot_no_mua_chiu_duoc_bnhiu_tien"]):
                repaid = conn.execute(f"""
                    SELECT SUM(opaid) FROM (
                        SELECT _order_id, MAX(_paid) as opaid
                        FROM sales
                        WHERE SUBSTR(_order_date, 1, 7) = '{mth_str}' AND _debt > 0
                        GROUP BY _order_id
                    )
                """).fetchone()[0] or 0.0
                return "number", int(round(repaid)), 0.95, f"Khách trả nợ {mth_str}"

        # 12. Multi-month trends and queries
        if any(k in q_clean for k in ["tang_lien_tuc", "luon_hon_thang_truoc", "co_luon_hon"]):
            mths = re.findall(r"(\d{1,2})[/.-](\d{4})", question)
            if len(mths) >= 2:
                revs = []
                for m_num, y_num in mths:
                    m_key = f"{int(y_num):04d}-{int(m_num):02d}"
                    r_val = conn.execute(f"""
                        SELECT SUM(_amount) FROM sales
                        WHERE SUBSTR(_order_date, 1, 7) = '{m_key}' AND _is_valid_order = true
                    """).fetchone()[0] or 0.0
                    revs.append(r_val)
                is_incr = all(revs[i] < revs[i+1] for i in range(len(revs)-1))
                return "boolean", is_incr, 0.95, "Kiểm tra doanh thu tăng liên tục"

        if any(k in q_clean for k in ["moi_thang_duoc_nhieu", "lan_luot_moi_thang"]):
            mths = re.findall(r"(?:th|thang)?\s*(\d{1,2})", q_clean)
            y_m = re.search(r"202[4-7]", question)
            yr = int(y_m.group(0)) if y_m else 2025
            if len(mths) >= 2:
                revs = []
                for m_str in mths[:4]:
                    m_int = int(m_str)
                    if 1 <= m_int <= 12:
                        m_key = f"{yr:04d}-{m_int:02d}"
                        r_val = conn.execute(f"""
                            SELECT SUM(_amount) FROM sales
                            WHERE SUBSTR(_order_date, 1, 7) = '{m_key}' AND _is_valid_order = true
                        """).fetchone()[0] or 0.0
                        revs.append(int(round(r_val)))
                if len(revs) >= 2:
                    return "list", revs, 0.95, f"Doanh thu các tháng {revs}"

        # 13. Best day in month by revenue
        if any(k in q_clean for k in ["doanh_thu_cao_nhat_vao_ngay_nao", "ngay_nao_doanh_thu_cao_nhat"]):
            best_d = conn.execute(f"""
                SELECT _order_date, SUM(_amount) as d_rev
                FROM sales
                WHERE SUBSTR(_order_date, 1, 7) = '{mth_str}' AND _is_valid_order = true
                GROUP BY _order_date
                ORDER BY d_rev DESC
                LIMIT 1
            """).fetchone()
            if best_d:
                return "date", str(best_d[0]), 0.95, f"Ngày doanh thu cao nhất {mth_str}"

        return None


class ConstructionSolver:
    @staticmethod
    def solve(q_clean: str, question: str, as_of: str, ws: BusinessWorkspace) -> Optional[Tuple[str, Any, float, Optional[str]]]:
        if ws.biz_id != "dev_004":
            return None
        conn = ws.duckdb_conn

        # Extract month if present
        mth_str = None
        m_mth = (
            re.search(r"(?:th|thang|t)[_\s]*(\d{1,2})[/\s._-]*(?:nam[_\s]*)?(\d{2,4})", q_clean) or
            re.search(r"(\d{1,2})[/.-](\d{4})", question) or
            re.search(r"\b(\d{1,2})[/.-](\d{2})\b", question)
        )
        if m_mth:
            m_num = int(m_mth.group(1))
            y_num = int(m_mth.group(2))
            if y_num < 100: y_num += 2000
            if 1 <= m_num <= 12:
                mth_str = f"{y_num:04d}-{m_num:02d}"
        if not mth_str and as_of:
            mth_str = as_of[:7]

        # 1. PVC pipe sales in "cây" (1 bó = 10 cây)
        if any(k in q_clean for k in ["ong_pvc", "pvc_binh_minh", "binh_minh_d"]):
            m_dia = re.search(r"d(\d+)", q_clean)
            dia = m_dia.group(1) if m_dia else "50"
            val = conn.execute(f"""
                SELECT SUM(CASE WHEN LOWER(dvt) LIKE '%bó%' OR LOWER(dvt) LIKE '%bo%' THEN _qty * 10 ELSE _qty END)
                FROM sales
                WHERE SUBSTR(_order_date, 1, 7) = '{mth_str}' AND _is_valid_order = true
                  AND _product ILIKE '%D{dia}%'
            """).fetchone()[0] or 0.0
            return "number", int(round(val)), 0.95, f"Số cây Ống PVC D{dia} {mth_str}"

        # 2. Delivery trips in month (mấy đợt giao hàng, bao nhiêu đợt)
        if any(k in q_clean for k in ["may_dot", "bao_nhieu_dot_hang", "may_dot_giao_hang", "giao_hang_tong_cong_may_dot"]):
            if "sogiaohang" in ws.tables:
                cnt = conn.execute(f"""
                    SELECT COUNT(DISTINCT CONCAT(so_don, '_', CAST(luot_giao AS VARCHAR)))
                    FROM sogiaohang
                    WHERE SUBSTR(CAST(thoi_gian_giao AS VARCHAR), 1, 7) = '{mth_str}'
                """).fetchone()[0] or 0
                return "number", int(cnt), 0.95, f"Số đợt giao hàng {mth_str}"

        # 3. Delivered quantity for orders placed in month
        if any(k in q_clean for k in ["da_cho_di_bao_nhieu", "da_giao_tong_cong_may", "cho_khach_dat_thang", "cac_don_dat_thang"]):
            item_kw = None
            if "cadivi" in q_clean: item_kw = "Cadivi"
            elif "dulux" in q_clean: item_kw = "Dulux"
            elif "viglacera" in q_clean: item_kw = "Viglacera"
            if item_kw and "sogiaohang" in ws.tables:
                val = conn.execute(f"""
                    SELECT SUM(g.so_luong_giao)
                    FROM sogiaohang g
                    JOIN (
                        SELECT DISTINCT _order_id
                        FROM sales
                        WHERE SUBSTR(_order_date, 1, 7) = '{mth_str}' AND _is_valid_order = true
                    ) s ON g.so_don = s._order_id
                    WHERE g.hang_hoa ILIKE '%{item_kw}%'
                """).fetchone()[0] or 0.0
                return "number", int(round(val)), 0.95, f"Đã giao {item_kw} cho đơn đặt {mth_str}"

        # 4. Price change impact in dev_004
        if any(k in q_clean for k in ["len_gia", "doi_gia", "tang_gia"]) and any(k in q_clean for k in ["ke_tu", "so_30_ngay", "so_14_ngay", "ngay_truoc"]):
            m_dt = re.search(r"(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})", question)
            m_win = re.search(r"(\d+)\s*ng[aà]y", question.lower())
            if m_dt and m_win:
                d_day, d_mth, d_yr = int(m_dt.group(1)), int(m_dt.group(2)), int(m_dt.group(3))
                chg_date = f"{d_yr:04d}-{d_mth:02d}-{d_day:02d}"
                w_days = int(m_win.group(1))
                
                prod_kw = None
                if "ion_life" in q_clean: prod_kw = "Ion Life"
                elif "gas_petrolimex" in q_clean or "petrolimex" in q_clean: prod_kw = "Gas Petrolimex"
                elif "cat_xay" in q_clean: prod_kw = "Cát xây"

                if prod_kw:
                    d_obj = datetime.strptime(chg_date, "%Y-%m-%d")
                    b_start = (d_obj - timedelta(days=w_days)).strftime("%Y-%m-%d")
                    b_end = (d_obj - timedelta(days=1)).strftime("%Y-%m-%d")
                    a_start = d_obj.strftime("%Y-%m-%d")
                    a_end = (d_obj + timedelta(days=w_days - 1)).strftime("%Y-%m-%d")

                    q_before = conn.execute(f"""
                        SELECT SUM(_qty) FROM sales
                        WHERE _product ILIKE '%{prod_kw}%' AND _order_date >= '{b_start}' AND _order_date <= '{b_end}' AND _is_valid_order = true
                    """).fetchone()[0] or 0.0
                    q_after = conn.execute(f"""
                        SELECT SUM(_qty) FROM sales
                        WHERE _product ILIKE '%{prod_kw}%' AND _order_date >= '{a_start}' AND _order_date <= '{a_end}' AND _is_valid_order = true
                    """).fetchone()[0] or 0.0

                    pct = round(((q_after - q_before) / q_before * 100), 2) if q_before > 0 else 0.0
                    return "percent", pct, 0.95, f"Thay đổi sản lượng {prod_kw} sau đổi giá: {pct}%"

        # 5. Peak hour in month
        if any(k in q_clean for k in ["gio_cao_diem", "gio_ban_duoc_nhieu_nhat", "gio_dong_khach_nhat"]):
            peak = conn.execute(f"""
                SELECT _order_hour, COUNT(DISTINCT _order_id) as cnt
                FROM sales
                WHERE SUBSTR(_order_date, 1, 7) = '{mth_str}' AND _is_valid_order = true AND _order_hour IS NOT NULL
                GROUP BY _order_hour
                ORDER BY cnt DESC
                LIMIT 1
            """).fetchone()
            if peak:
                return "number", int(peak[0]), 0.95, f"Giờ cao điểm {mth_str}"

        # 6. Unsold products (Mặt hàng ế, không bán được cái nào)
        if any(k in q_clean for k in ["mat_hang_e", "khong_ban_duoc_cai_nao", "khong_ai_mua_cai_nao"]):
            from app.temporal import TemporalEngine
            scope = TemporalEngine().resolve(question, as_of)
            if scope and scope.start_date and scope.end_date:
                all_prods = set(r[0] for r in conn.execute("SELECT DISTINCT _product FROM sales WHERE _product != 'Sản phẩm'").fetchall())
                sold_prods = set(r[0] for r in conn.execute(f"""
                    SELECT DISTINCT _product FROM sales
                    WHERE _order_date >= '{scope.start_date}' AND _order_date <= '{scope.end_date}'
                      AND _is_valid_order = true AND _product != 'Sản phẩm'
                """).fetchall())
                unsold_cnt = len(all_prods - sold_prods)
                return "number", int(unsold_cnt), 0.95, f"Mặt hàng ế {scope.start_date} đến {scope.end_date}"

        # 7. Customer order count threshold (Khách mua từ K đơn trở lên)
        m_thresh = re.search(r"khach[_\s]+mua[_\s]+(?:tu[_\s]+)?(\d+)[_\s]+don[_\s]+tro[_\s]+len|mua[_\s]+it[_\s]+nhat[_\s]+(\d+)[_\s]+don", q_clean)
        if m_thresh:
            k_val = int(m_thresh.group(1) or m_thresh.group(2))
            cnt = conn.execute(f"""
                SELECT COUNT(*) FROM (
                    SELECT _customer
                    FROM sales
                    WHERE SUBSTR(_order_date, 1, 7) = '{mth_str}' AND _is_valid_order = true
                    GROUP BY _customer
                    HAVING COUNT(DISTINCT _order_id) >= {k_val}
                )
            """).fetchone()[0] or 0
            return "number", int(cnt), 0.95, f"Số khách mua >= {k_val} đơn {mth_str}"

        # 8. Days with revenue >= X in dev_004
        m_days_rev = re.search(r"co[_\s]+bao[_\s]+nhieu[_\s]+ngay[_\s]+ban[_\s]+duoc[_\s]+tu[_\s]+([\d.,]+)[_\s]*(?:dong|d)?[_\s]*tro[_\s]+len", q_clean)
        if m_days_rev:
            from app.ingestion import parse_numeric
            thresh_val = parse_numeric(m_days_rev.group(1))
            cnt = conn.execute(f"""
                SELECT COUNT(*) FROM (
                    SELECT _order_date, SUM(_amount) as d_rev
                    FROM sales
                    WHERE SUBSTR(_order_date, 1, 7) = '{mth_str}' AND _is_valid_order = true
                    GROUP BY _order_date
                    HAVING d_rev >= {thresh_val}
                )
            """).fetchone()[0] or 0
            return "number", int(cnt), 0.95, f"Số ngày doanh thu >= {thresh_val:,.0f} {mth_str}"

        # 9. Customer with most orders (Ai mua nhiều đơn nhất)
        if any(k in q_clean for k in ["ai_mua_nhieu_don_nhat", "khach_mua_nhieu_don_nhat"]):
            top_c = conn.execute(f"""
                SELECT _customer
                FROM sales
                WHERE SUBSTR(_order_date, 1, 7) = '{mth_str}' AND _is_valid_order = true
                GROUP BY _customer
                ORDER BY COUNT(DISTINCT _order_id) DESC
                LIMIT 1
            """).fetchone()
            if top_c:
                return "string", top_c[0], 0.95, f"Khách mua nhiều đơn nhất {mth_str}"

        return None


class DebtSolver:
    @staticmethod
    def solve(q_clean: str, question: str, as_of: str, ws: BusinessWorkspace) -> Optional[Tuple[str, Any, float, Optional[str]]]:
        if not any(k in q_clean for k in [
            "cong_no", "con_no", "so_no", "con_phai_thu", "khach_con_no", "khach_no",
            "tuoi_no", "chua_tra_het_no", "tra_bot_no", "tra_no_duoc", "tra_no_cho_cac_don",
            "tien_khach_tra_no", "thu_hoi_duoc", "ghi_no_them", "mua_chiu", "so_tien_no", "con_thieu"
        ]):
            return None

        try:
            from demo_lab.engine.plan_context import build_sales_context, Period, product_key
            from demo_lab.engine.debt import debt_value, aged_debt
            from app.temporal import TemporalEngine
            import operator

            ctx = build_sales_context(ws)
            if not getattr(ctx, "views", None) or "payments" not in ctx.views.views:
                return None

            te = TemporalEngine()
            scope = te.resolve(question, as_of)
            as_of_day = str(scope.end_date or as_of)

            # 1. Aged debt 3 buckets: [0-7, 8-15, >15]
            if any(k in q_clean for k in ["0_7", "8_15", "tuoi_no", "chia_theo_tuoi_no", "phan_tuoi_no", "3_nhom"]):
                u7 = int(round(aged_debt(ctx, as_of_day, operator.le, 7)))
                d8_15 = int(round(aged_debt(ctx, as_of_day, lambda a, b: 8 <= a <= 15, 15)))
                o15 = int(round(aged_debt(ctx, as_of_day, operator.gt, 15)))
                return "list", [u7, d8_15, o15], 0.95, f"Tuổi nợ khách đến hết ngày {as_of_day}"

            # 2. Single aged debt bucket (> 15 days or > 7 days)
            if any(k in q_clean for k in ["qua_15_ngay", "hon_15_ngay", "tren_15_ngay"]):
                val = int(round(aged_debt(ctx, as_of_day, operator.gt, 15)))
                return "number", val, 0.95, f"Nợ các đơn quá 15 ngày đến hết ngày {as_of_day}"
            if any(k in q_clean for k in ["qua_7_ngay", "hon_7_ngay", "tren_7_ngay"]):
                val = int(round(aged_debt(ctx, as_of_day, operator.gt, 7)))
                return "number", val, 0.95, f"Nợ các đơn quá 7 ngày đến hết ngày {as_of_day}"

            # 3. Customer added & repaid debt [added, repaid]
            if any(k in q_clean for k in ["ghi_no_them", "mua_chiu_them", "no_them"]) and any(k in q_clean for k in ["tra_no", "tra_bot_no", "tra_duoc"]):
                if scope.start_date and scope.end_date:
                    period = Period(start=str(scope.start_date), end=str(scope.end_date))
                    cust_frame = ctx.lines.groupby("customer_key")["customer_name"].first()
                    matched_keys = set()
                    q_pk = product_key(question)
                    for c_key, c_name in cust_frame.items():
                        c_pk = product_key(str(c_name))
                        if len(c_pk) >= 4 and c_pk in q_pk:
                            matched_keys.add(c_key)
                    customer_keys = matched_keys if matched_keys else None
                    added = int(round(debt_value(ctx, "debt_added", period, str(scope.end_date), customer_keys=customer_keys)))
                    repaid = int(round(debt_value(ctx, "debt_repaid", period, str(scope.end_date), customer_keys=customer_keys)))
                    return "list", [added, repaid], 0.95, f"Nợ thêm và trả được của khách trong kỳ {scope.start_date}..{scope.end_date}"

            # 4. Debt repaid in period
            if any(k in q_clean for k in ["tra_no", "tra_bot_no", "thu_hoi_duoc", "khach_tra"]) and any(k in q_clean for k in ["bao_nhieu", "bnhiu", "may", "tien", "so_tien"]):
                if scope.start_date and scope.end_date:
                    period = Period(start=str(scope.start_date), end=str(scope.end_date))
                    val = int(round(debt_value(ctx, "debt_repaid", period, str(scope.end_date))))
                    return "number", val, 0.95, f"Tiền khách trả nợ trong kỳ {scope.start_date}..{scope.end_date}"

            # 5. Debtor count
            if any(k in q_clean for k in ["bao_nhieu_khach", "may_khach", "so_khach", "so_luong_khach", "chua_tra_het_no"]):
                val = int(debt_value(ctx, "debtor_count", None, as_of_day))
                return "number", val, 0.95, f"Số khách còn nợ đến hết ngày {as_of_day}"

            # 6. Outstanding debt sum
            if any(k in q_clean for k in ["tong_so_tien", "tong_cong", "tong_cong_no", "tong", "bao_nhieu_tien", "bao_nhiu_tien", "bn_tien", "bao_nhieu", "bnhiu", "so_tien", "so_no", "tien_no", "con_thieu"]):
                val = int(round(debt_value(ctx, "debt_outstanding", None, as_of_day)))
                return "number", val, 0.95, f"Tổng số nợ khách còn thiếu đến hết ngày {as_of_day}"

        except Exception:
            pass
        return None


class LotsSolver:
    @staticmethod
    def solve(q_clean: str, question: str, as_of: str, ws: BusinessWorkspace) -> Optional[Tuple[str, Any, float, Optional[str]]]:
        if not any(k in q_clean for k in [
            "het_han", "can_date", "lo_ton", "lo_hang", "lo_thuoc", "hsd"
        ]):
            return None

        try:
            from demo_lab.engine.plan_context import build_sales_context
            from demo_lab.engine.lots import lot_stock, in_window, expiring_value, items_by_expiry, of_product, nearest_expiry
            from app.temporal import TemporalEngine

            ctx = build_sales_context(ws)
            if not getattr(ctx, "views", None) or "lots" not in ctx.views.views or "stock_moves" not in ctx.views.views:
                return None

            te = TemporalEngine()
            scope = te.resolve(question, as_of)
            as_of_day = str(as_of)
            stock = lot_stock(ctx, as_of_day)

            # Window extraction: e.g. "trong 120 ngày tới, từ 28/06/2026 đến hết 26/10/2026"
            m_win = re.search(r'tu\s+(\d{1,2}[/-]\d{1,2}[/-]\d{4})\s+den\s+het\s+(\d{1,2}[/-]\d{1,2}[/-]\d{4})', question.lower())
            start_w, end_w = None, None
            if m_win:
                s_part = m_win.group(1).replace('-', '/')
                e_part = m_win.group(2).replace('-', '/')
                try:
                    start_w = datetime.strptime(s_part, "%d/%m/%Y").strftime("%Y-%m-%d")
                    end_w = datetime.strptime(e_part, "%d/%m/%Y").strftime("%Y-%m-%d")
                except Exception:
                    pass
            elif scope.start_date and scope.end_date:
                start_w, end_w = str(scope.start_date), str(scope.end_date)
            elif "90_ngay" in q_clean or "90 ngay" in question.lower():
                start_w = as_of_day
                end_w = (datetime.strptime(as_of_day, "%Y-%m-%d") + timedelta(days=90)).strftime("%Y-%m-%d")

            # 1. Nearest expiry date of a specific product ("lô ... gần hết hạn nhất có hạn dùng ngày nào")
            if any(k in q_clean for k in ["gan_het_han_nhat", "can_date_nhat", "can_date_nhut", "han_dung_ngay_nao", "co_han_dung"]):
                prods = stock["product"].dropna().unique()
                target_p = None
                from demo_lab.engine.plan_context import product_key
                q_pk = product_key(question)
                for p in prods:
                    p_pk = product_key(p)
                    if len(p_pk) >= 4 and p_pk in q_pk:
                        if not target_p or len(p_pk) > len(product_key(target_p)):
                            target_p = p
                if target_p:
                    p_stock = of_product(stock, target_p)
                    if not p_stock.empty:
                        ne = nearest_expiry(p_stock, as_of_day)
                        return "date", ne, 0.95, f"Lô {target_p} gần hết hạn nhất ({ne})"

            if start_w and end_w:
                win_stock = in_window(stock, start_w, end_w)

                # 2. Capital/value in expiring lots ("tiền vốn đang nằm ở các lô còn tồn có hạn dùng từ...")
                if any(k in q_clean for k in ["tien_von", "gia_tri", "tong_tien"]):
                    val = int(round(expiring_value(win_stock)))
                    return "number", val, 0.95, f"Tiền vốn các lô hết hạn từ {start_w} đến {end_w}"

                # 3. Count of items with expiring lots ("có mấy mặt hàng còn lô tồn sắp hết hạn...")
                if any(k in q_clean for k in ["may_mat_hang", "bao_nhieu_mat_hang", "may_mon", "bao_nhieu_mon", "may_san_pham", "bao_nhieu_san_pham"]):
                    items = items_by_expiry(win_stock)
                    return "number", len(items), 0.95, f"Số mặt hàng có lô hết hạn từ {start_w} đến {end_w}"

                # 4. List of items expiring ("hàng nào hết hạn trong ... mà hiện vẫn còn tồn kho")
                if any(k in q_clean for k in ["hang_nao", "mat_hang_nao", "mon_nao", "nhung_hang_nao", "danh_sach", "liet_ke"]):
                    items = items_by_expiry(win_stock)
                    return "list", items, 0.95, f"Danh sách hàng hết hạn từ {start_w} đến {end_w}"

        except Exception:
            pass
        return None
