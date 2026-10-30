import os
import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import pandas as pd
import duckdb
from app.config import DATA_TRAIN_DIR, DATA_TEST_DIR

def normalize_text(s: Any) -> str:
    if s is None or pd.isna(s):
        return ""
    s = str(s).strip()
    s = unicodedata.normalize("NFC", s)
    return re.sub(r"\s+", " ", s)

def strip_accents(s: Any) -> str:
    if s is None or pd.isna(s):
        return ""
    s = str(s)
    s = unicodedata.normalize("NFD", s)
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    s = s.replace("đ", "d").replace("Đ", "D")
    s = re.sub(r"[^\w\s]", "", s.lower())
    s = re.sub(r"\s+", "_", s.strip())
    return s if s else "col"

def find_header_row(df_raw: pd.DataFrame, max_scan: int = 10) -> int:
    best_row = 0
    best_score = -1
    keywords = [
        'ma', 'ngay', 'ten', 'so_luong', 'don_vi', 'dv', 'gia', 'thanh_tien', 'trang_thai',
        'khach', 'san_pham', 'don_hang', 'id', 'date', 'name', 'sl', 'dvt', 'tien', 'tt',
        'doanh_thu', 'ghi_chu', 'thuoc', 'nhan_vien', 'tho', 'bien_so', 'han_dung', 'hang', 'loai', 'he_so'
    ]
    for r in range(min(max_scan, len(df_raw))):
        row = df_raw.iloc[r]
        non_null = row.dropna()
        if len(non_null) < 2:
            continue
        str_cells = [strip_accents(x).lower() for x in non_null]
        # Match keywords using word boundaries for short words
        kw_matches = 0
        for c in str_cells:
            for k in keywords:
                if len(k) <= 4:
                    if re.search(r'\b' + k + r'\b', c) or k == c:
                        kw_matches += 1
                        break
                else:
                    if k in c:
                        kw_matches += 1
                        break
        num_count = sum(1 for x in non_null if isinstance(x, (int, float)) and not pd.isna(x))
        score = kw_matches * 5 + len(str_cells) - num_count * 10
        if score > best_score:
            best_score = score
            best_row = r
    return best_row

def parse_numeric(val: Any) -> float:
    if val is None or pd.isna(val):
        return 0.0
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip().lower()
    if not s or s in ("nan", "none", "null", "-", ""):
        return 0.0

    # Vietnamese shorthand with 'tr' in middle or end: e.g. "1tr190", "1tr040", "1tr", "2.5tr"
    m_tr = re.match(r'^([+-]?\d+(?:[.,]\d+)?)\s*(?:tr|trieu|triệu|m)\s*(\d*)$', s)
    if m_tr:
        base = float(m_tr.group(1).replace(",", "."))
        tail = m_tr.group(2)
        if tail:
            sign = -1.0 if base < 0 else 1.0
            return sign * (abs(int(base)) * 1_000_000.0 + float(f"0.{tail}") * 1_000_000.0)
        return base * 1_000_000.0

    # Vietnamese shorthand with 'k' in middle or end: e.g. "50k5", "50k", "100k"
    m_k = re.match(r'^([+-]?\d+(?:[.,]\d+)?)\s*(?:k|nghin|nghìn|ngan|ngàn)\s*(\d*)$', s)
    if m_k:
        base = float(m_k.group(1).replace(",", "."))
        tail = m_k.group(2)
        if tail:
            sign = -1.0 if base < 0 else 1.0
            return sign * (abs(int(base)) * 1_000.0 + float(f"0.{tail}") * 1_000.0)
        return base * 1_000.0

    # Check for unit multipliers: 'k', 'nghìn', 'tr', 'triệu', 'tỷ'
    mult = 1.0
    if re.search(r'(?:tr|trieu|triệu|m)$|(?:tr|trieu|triệu|m)\b', s):
        mult = 1_000_000.0
        s = re.sub(r'(?:tr|trieu|triệu|m)$|(?:tr|trieu|triệu|m)\b', '', s).strip()
    elif re.search(r'(?:k|nghin|nghìn|ngan|ngàn)$|(?:k|nghin|nghìn|ngan|ngàn)\b', s):
        mult = 1_000.0
        s = re.sub(r'(?:k|nghin|nghìn|ngan|ngàn)$|(?:k|nghin|nghìn|ngan|ngàn)\b', '', s).strip()
    elif re.search(r'(?:ty|tỷ|b)$|(?:ty|tỷ|b)\b', s):
        mult = 1_000_000_000.0
        s = re.sub(r'(?:ty|tỷ|b)$|(?:ty|tỷ|b)\b', '', s).strip()

    # match leading number, e.g. "1 ly", "2.5 kg", "25,000", "-50000"
    m = re.search(r'^([+-]?[\d\s,.]+)', s)
    if not m:
        return 0.0
    num_str = m.group(1).replace(" ", "")

    if mult == 1_000_000.0:
        if "," in num_str and "." in num_str:
            num_str = num_str.replace(".", "").replace(",", ".")
        elif "," in num_str:
            num_str = num_str.replace(",", ".")
    else:
        if "," in num_str and "." in num_str:
            if num_str.rfind(",") > num_str.rfind("."):
                num_str = num_str.replace(".", "").replace(",", ".")
            else:
                num_str = num_str.replace(",", "")
        elif "," in num_str:
            parts = num_str.split(",")
            if len(parts) == 2 and len(parts[1]) != 3:
                num_str = num_str.replace(",", ".")
            else:
                num_str = num_str.replace(",", "")
        elif "." in num_str:
            parts = num_str.split(".")
            if len(parts) > 1 and all(len(p) == 3 for p in parts[1:]):
                num_str = "".join(parts)
    try:
        return float(num_str) * mult
    except ValueError:
        return 0.0

def parse_date_str(val: Any, default_year: Optional[int] = None) -> Tuple[Optional[str], Optional[int]]:
    if val is None or pd.isna(val):
        return None, None
    if isinstance(val, (pd.Timestamp, type(pd.Timestamp.now().to_pydatetime()))) or hasattr(val, "strftime"):
        try:
            return val.strftime("%Y-%m-%d"), getattr(val, "hour", None)
        except Exception:
            pass
    # Support Excel integer or string serial (e.g. 45717 or '45717')
    if isinstance(val, str) and val.strip().isdigit() and 40000 <= int(val.strip()) <= 60000:
        val = int(val.strip())
    if isinstance(val, (int, float)) and 40000 <= val <= 60000:
        try:
            d = pd.to_datetime("1899-12-30") + pd.to_timedelta(val, "D")
            return d.strftime("%Y-%m-%d"), d.hour
        except Exception:
            pass

    s = str(val).strip().lower()
    # Format: "1 thg 6 2025" or "15 thg 11 2025"
    m_thg = re.search(r'(\d{1,2})\s*(?:thg|tháng|thang|t)\s*(\d{1,2})\s*(\d{4})', s)
    if m_thg:
        d, mth, y = int(m_thg.group(1)), int(m_thg.group(2)), int(m_thg.group(3))
        return f"{y:04d}-{mth:02d}-{d:02d}", None

    m_full = re.search(r'(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})(?:\s+(\d{1,2}):(\d{1,2}))?', s)
    if m_full:
        d, mth, y = int(m_full.group(1)), int(m_full.group(2)), int(m_full.group(3))
        hr = int(m_full.group(4)) if m_full.group(4) else None
        return f"{y:04d}-{mth:02d}-{d:02d}", hr

    m_iso = re.search(r'(\d{4})[/.-](\d{1,2})[/.-](\d{1,2})(?:\s+(\d{1,2}):(\d{1,2}))?', s)
    if m_iso:
        y, mth, d = int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3))
        hr = int(m_iso.group(4)) if m_iso.group(4) else None
        return f"{y:04d}-{mth:02d}-{d:02d}", hr

    # Format without year: "1/5", "15-11"
    m_dm = re.match(r'^(\d{1,2})[/.-](\d{1,2})$', s)
    if m_dm:
        d, mth = int(m_dm.group(1)), int(m_dm.group(2))
        yr = default_year if default_year else 2025
        return f"{yr:04d}-{mth:02d}-{d:02d}", None

    return None, None

def canonical_status(status_str: Any) -> str:
    if status_str is None or pd.isna(status_str):
        return "hoàn thành"
    s = normalize_text(status_str).lower()
    # Check completed first
    if any(k in s for k in ["hoàn thành", "hoan thanh", "thành công", "thanh cong", "đã xong", "da xong", "đã lấy", "da lay", "đã giao", "da giao", "giao thành công", "giao thanh cong", "đã giao hàng", "đã thanh toán", "da thanh toan"]):
        return "hoàn thành"
    if any(k in s for k in ["hủy", "huỷ", "cancel", "khách huỷ", "khach huy", "không giao được", "khong giao duoc", "thất bại", "that bai", "bom hàng", "bom hang", "chưa giao", "chua giao"]):
        return "huỷ"
    if any(k in s for k in ["trả hàng", "tra hang", "hoàn hàng", "hoan hang", "đổi trả", "doi tra", "đã hoàn", "da hoan", "đã trả", "da tra", "khách trả", "hoàn trả", "hoan tra", "trả lại", "tra lai", "trả", "doi_tra"]):
        return "trả hàng"
    if any(k in s for k in ["đang giao", "dang giao", "chờ giao", "cho giao", "vận chuyển", "van chuyen", "đang gửi", "dang gui", "đang xử lý", "dang xu ly", "chờ xử lý"]):
        return "đang giao"
    return "hoàn thành"

class BusinessWorkspace:
    def __init__(self, biz_id: str, data_dir: Path):
        self.biz_id = biz_id
        self.dir_path = data_dir / biz_id
        self.tables: Dict[str, pd.DataFrame] = {}
        self.duckdb_conn = duckdb.connect(":memory:")
        self.readme_text = ""
        self.sales_table_name = "sales"
        self._load()

    def _load(self):
        readme_path = self.dir_path / "README.md"
        if readme_path.exists():
            with open(readme_path, "r", encoding="utf-8", errors="ignore") as f:
                self.readme_text = f.read()

        sqlite_files = list(self.dir_path.glob("*.sqlite"))
        if sqlite_files:
            self._load_sqlite(sqlite_files[0])
            return

        # Some contest packages contain the same workbook twice: one UTF-8 filename
        # and one mojibake filename.  Read one physical copy only; never deduplicate
        # rows inside a real table here.
        csv_files = list(self.dir_path.glob("*.csv"))
        xlsx_files = [f for f in self.dir_path.glob("*.xlsx") if not f.name.startswith("~")]
        seen_file_hashes = set()
        unique_files = []
        for f in csv_files + xlsx_files:
            try:
                digest = __import__("hashlib").sha256(f.read_bytes()).digest()
            except Exception:
                digest = None
            if digest is not None and digest in seen_file_hashes:
                continue
            if digest is not None:
                seen_file_hashes.add(digest)
            unique_files.append(f)
        csv_files = [f for f in unique_files if f.suffix.lower() == ".csv"]
        xlsx_files = [f for f in unique_files if f.suffix.lower() == ".xlsx"]

        sales_dfs = []
        for f in csv_files:
            tbl_name = strip_accents(f.stem)
            try:
                df = pd.read_csv(f, encoding="utf-8", low_memory=False)
            except Exception:
                try:
                    df = pd.read_csv(f, encoding="utf-8-sig", low_memory=False)
                except Exception:
                    df = pd.read_csv(f, encoding="cp1252", errors="ignore", low_memory=False)
            self._process_and_register(tbl_name, df, sales_dfs)

        for f in xlsx_files:
            try:
                ef = pd.ExcelFile(f, engine="calamine")
                sheet_names = ef.sheet_names
            except Exception:
                try:
                    ef = pd.ExcelFile(f, engine="openpyxl")
                    sheet_names = ef.sheet_names
                except Exception:
                    continue

            is_monthly_sales = any(re.match(r'^(?:t|thang)?[_\s-]*(?:\d{1,2}|\d{6}|\d{1,2}[_/-]?\d{4})$', strip_accents(s).lower()) for s in sheet_names)
            if is_monthly_sales:
                combined_rows = []
                for s in sheet_names:
                    raw_df = ef.parse(s, header=None, nrows=10)
                    h_row = find_header_row(raw_df)
                    sheet_df = ef.parse(s, header=h_row)
                    sheet_df["_sheet"] = s
                    sheet_df["_source_file"] = f.stem
                    sheet_df["_source_year"] = self._infer_year(f.stem) or self._infer_year(s)
                    combined_rows.append(sheet_df)
                if combined_rows:
                    merged = pd.concat(combined_rows, ignore_index=True)
                    self._process_and_register(strip_accents(f.stem), merged, sales_dfs)
            else:
                for s in sheet_names:
                    raw_df = ef.parse(s, header=None, nrows=10)
                    h_row = find_header_row(raw_df)
                    sheet_df = ef.parse(s, header=h_row)
                    sheet_df["_sheet"] = s
                    sheet_df["_source_file"] = f.stem
                    sheet_df["_source_year"] = self._infer_year(f.stem) or self._infer_year(s)
                    file_stem = strip_accents(f.stem)
                    sheet_stem = strip_accents(s)
                    if len(sheet_names) == 1:
                        self._process_and_register(file_stem, sheet_df, sales_dfs)
                        if sheet_stem not in ("sheet1", "sheet_1", "trang_tinh1"):
                            self._process_and_register(sheet_stem, sheet_df, sales_dfs)
                    else:
                        self._process_and_register(sheet_stem, sheet_df, sales_dfs)
                        self._process_and_register(f"{file_stem}_{sheet_stem}", sheet_df, sales_dfs)
            try:
                ef.close()
            except Exception:
                pass

        # Check if CSV-based POS model (don_hang + chi_tiet_don) exists
        if "don_hang" in self.tables and "chi_tiet_don" in self.tables:
            try:
                self._unify_csv_pos()
                return
            except Exception as e:
                self._join_error = repr(e)

        # Check if Header + Detail POS model exists (Excel / modular)
        # Covers: biz_106, biz_108, biz_109, biz_119, biz_120, biz_124, biz_128
        hd_table = next((t for t in ["danhsachhoadon", "dulieubanhang", "banhang_hoadon"] if t in self.tables), None)
        ct_tables = [t for t in self.tables if (t.startswith("danhsachhoadonchitiet") and not t.endswith("lo")) or t in ["chitiethoadon", "hoadonchitiet", "banhang_chitiethoadon"]]
        if hd_table and ct_tables:
            try:
                if self._unify_excel_pos(hd_table, ct_tables):
                    return
            except Exception as e:
                self._excel_join_error = repr(e)

        if sales_dfs:
            unified_sales = pd.concat(sales_dfs, ignore_index=True)
            self._standardize_sales_table(unified_sales)
        elif self.tables:
            candidates = [t for t in self.tables.items() if not any(k in t[0].lower() for k in ["_lo", "bantheolo", "chitietlo", "nhaphang", "danhmuc", "quydoi"])]
            if candidates:
                largest = max(candidates, key=lambda x: len(x[1]))
            else:
                largest = max(self.tables.items(), key=lambda x: len(x[1]))
            self._standardize_sales_table(largest[1].copy())

        # A few mixed Excel/POS packages can register a partially normalized
        # table before the first join attempt.  Retry the canonical POS join
        # after fallback normalization so debt/date/order fields are preserved.
        if "don_hang" in self.tables and "chi_tiet_don" in self.tables:
            if "_debt" not in self.tables.get("sales", pd.DataFrame()).columns:
                try:
                    self._unify_csv_pos()
                except Exception as e:
                    self._join_error_retry = repr(e)

    @staticmethod
    def _infer_year(value: Any) -> Optional[int]:
        m = re.search(r"(?:19|20)\d{2}", str(value or ""))
        return int(m.group(0)) if m else None

    def _unify_csv_pos(self):
        # CSV/POS exports use different Vietnamese headers from shop to shop.
        # Build the join from semantic candidates instead of assuming one schema.
        def pick(table, candidates, required=False):
            df = self.tables.get(table, pd.DataFrame())
            cols = list(df.columns)
            for c in candidates:
                if c in cols:
                    if len(df) > 0 and df[c].notna().sum() > 0:
                        return c
            for c in candidates:
                if c in cols:
                    return c
            if required:
                raise KeyError(f"Missing {table} column; tried {candidates}")
            return None
        def qi(name):
            return '"' + str(name).replace('"', '""') + '"'
        def clean_money(col_expr):
            return f"(CASE WHEN TRY_CAST({col_expr} AS DOUBLE) IS NOT NULL THEN TRY_CAST({col_expr} AS DOUBLE) ELSE TRY_CAST(REGEXP_REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(CAST({col_expr} AS VARCHAR), 'đ', ''), '₫', ''), '.', ''), ',', ''), '[^0-9-]', '', 'g') AS DOUBLE) END)"
        def clean_qty(col_expr):
            return f"TRY_CAST(REPLACE(CAST({col_expr} AS VARCHAR), ',', '.') AS DOUBLE)"

        oid = pick("don_hang", ["so_ct", "ma_chung_tu", "so_hd", "ma_hoa_don", "mahoadon", "so_phieu", "order_id", "ma_don"], True)
        ddate = pick("don_hang", ["date", "ngayban", "ngay_lap", "ngaylap", "thoigianlap", "thoi_gian", "ngay", "ngay_ban", "ngay_dat_hang", "ngay_tao"], True)
        status = pick("don_hang", ["xu_ly", "trang_thai", "tinh_trang", "tinhtrang", "status", "tinh_trang_don", "trang_thai_don_hang"])
        customer = pick("don_hang", ["ma_khach_mua", "ma_the", "so_kh", "ma_kh", "makhachhang", "khach_hang", "khach", "customer_id", "ten_kh"])
        debt = pick("don_hang", ["con_no", "con_lai", "cong_no", "conphaithu", "no_con", "du_no"])
        total = pick("don_hang", ["thanh_tien", "tong_bill", "tong_cong", "tongthanhtoan", "tong_thanh_toan", "tong_don", "phai_thu", "tong_tien"])
        paid = pick("don_hang", ["khach_tra", "khachdatra", "da_tra", "tien_da_tra", "thanh_toan", "da_thu"])
        channel = pick("don_hang", ["loai_ban", "kenh_ban", "kenhbandon", "kenh", "loai_don", "nguon_don"])
        payment_method = pick("don_hang", ["tra_bang", "hinh_thuc_thanh_toan", "hinh_thuc_tt", "phuong_thuc_tt", "phuongthuctt", "phuong_thuc_thanh_toan", "pttt"])

        detail_oid = pick("chi_tiet_don", ["ma_bill", "ma_don", "ma_hoa_don", "mahoadon", "ma_chung_tu", "ma_don_hang", "so_ct", "ma_giao_dich"], True)
        product_id = pick("chi_tiet_don", ["ma_hang_ban", "ma_hhoa", "id_sp", "ma_hang", "mahanghoa", "ma_san_pham", "ma_mat_hang", "sku"])
        qty = pick("chi_tiet_don", ["sl_quy_doi", "slquydoi", "so_luong_quy_doi", "sl", "so_luong", "soluong", "slg", "so_luong_san_pham"], True)
        base_qty_col = pick("chi_tiet_don", ["quy_ra_dv_le", "so_luong_le", "sl_quy_doi", "slquydoi"])
        price = pick("chi_tiet_don", ["gia_1_dv", "don_gia_d", "giadonvi", "gia_don_vi", "don_gia", "gia_ban", "gia", "gia_niem_yet", "gia_san_pham"])
        amount = pick("chi_tiet_don", ["tien_ban", "cong", "ttien", "trigia", "thanh_tien", "tri_gia", "amount", "tong_tien"])
        cost = pick("chi_tiet_don", ["gia_von_luc_ban", "giavonlucban", "gia_von", "tien_von"])

        sp_table = next((t for t in ["san_pham", "danh_sach_hang_hoa", "danhsachsanpham", "banhang_hanghoa"] if t in self.tables), None)
        sp_id = pick(sp_table, ["ma_hh", "sku", "ma_hang_hoa", "mahanghoa", "ma_hang", "ma_san_pham_ban", "ma_vach_ean", "ma_hh_lien_quan", "ma_vach", "ma_barcode"]) if sp_table else None
        sp_name = pick(sp_table, ["ten_san_pham", "ten_hang", "ten_hang_hoa", "tengoi", "san_pham", "ten_sp", "mon"]) if sp_table else None
        sp_cat = pick(sp_table, ["nhom_hang", "danh_muc", "nhom", "loai_hang", "danhmuc", "category"]) if sp_table else None

        k_table = next((t for t in ["khach_hang", "danh_sach_khach_hang", "danhsachkhachhang", "banhang_khachhang"] if t in self.tables), None)
        k_id = pick(k_table, ["ma_khach_lesi", "ma_kh", "ma_khach", "makhachhang", "customer_id", "ma_khach_mua", "ma_khach_hang"]) if k_table else None
        k_name = pick(k_table, ["kh", "khach_lesi", "ten_khach", "ten_khach_hang", "tengoi", "khach_hang_ten", "ten_kh"]) if k_table else None
        k_group = pick(k_table, ["nhom", "nhom_khach", "nhom_khach_hang", "loai_khach", "hang", "loai_hinh_khach", "hang_khach", "phan_loai"]) if k_table else None

        status_expr = f"LOWER(CAST(d.{qi(status)} AS VARCHAR))" if status else "''"
        cust_expr = f"CAST(d.{qi(customer)} AS VARCHAR)" if customer else "NULL"
        join_product = f"LEFT JOIN {qi(sp_table)} sp ON CAST(c.{qi(product_id)} AS VARCHAR)=CAST(sp.{qi(sp_id)} AS VARCHAR)" if sp_table and product_id and sp_id else ""
        join_customer = f"LEFT JOIN {qi(k_table)} k ON CAST(d.{qi(customer)} AS VARCHAR)=CAST(k.{qi(k_id)} AS VARCHAR)" if k_table and customer and k_id else ""
        name_expr = f"COALESCE(CAST(sp.{qi(sp_name)} AS VARCHAR), CAST(c.{qi(product_id)} AS VARCHAR))" if sp_table and sp_name and product_id else f"CAST(c.{qi(product_id)} AS VARCHAR)" if product_id else "'Sản phẩm'"
        customer_expr = f"COALESCE(CAST(k.{qi(k_name)} AS VARCHAR), {cust_expr}, 'Khách lẻ')" if k_table and k_name else f"COALESCE({cust_expr}, 'Khách lẻ')"
        cat_expr = f"COALESCE(CAST(sp.{qi(sp_cat)} AS VARCHAR), '')" if sp_table and sp_cat else "''"
        k_group_expr = f"COALESCE(CAST(k.{qi(k_group)} AS VARCHAR), '')" if k_table and k_group else "''"
        channel_expr = f"CAST(d.{qi(channel)} AS VARCHAR)" if channel else "''"
        pm_expr = f"CAST(d.{qi(payment_method)} AS VARCHAR)" if payment_method else "''"

        amount_expr = clean_money(f"c.{qi(amount)}") if amount else (f"{clean_qty(f'c.{qi(qty)}')} * {clean_money(f'c.{qi(price)}')}" if price else "0.0")
        qty_expr = clean_money(f"c.{qi(qty)}")
        price_expr = clean_money(f"c.{qi(price)}") if price else "0.0"
        cost_expr = clean_money(f"c.{qi(cost)}") if cost else "0.0"
        debt_expr = clean_money(f"d.{qi(debt)}") if debt else "0.0"
        order_total_expr = clean_money(f"d.{qi(total)}") if total else amount_expr
        paid_expr = clean_money(f"d.{qi(paid)}") if paid else "0.0"
        base_qty_expr = clean_money(f"c.{qi(base_qty_col)}") if base_qty_col else qty_expr

        sql = f"""
        CREATE OR REPLACE VIEW sales AS
        WITH dedup_ct AS (SELECT DISTINCT * FROM chi_tiet_don)
        SELECT
          CAST(d.{qi(oid)} AS VARCHAR) AS _order_id,
          CAST(d.{qi(ddate)} AS VARCHAR) AS _order_date,
          12 AS _order_hour,
          CASE WHEN {status_expr} LIKE '%hủy%' OR {status_expr} LIKE '%huỷ%' OR {status_expr} LIKE '%cancel%' THEN 'huỷ'
               WHEN {status_expr} LIKE '%trả%' OR {status_expr} LIKE '%return%' THEN 'trả hàng' ELSE 'hoàn thành' END AS _status,
          NOT ({status_expr} LIKE '%hủy%' OR {status_expr} LIKE '%huỷ%' OR {status_expr} LIKE '%cancel%' OR {status_expr} LIKE '%trả%' OR {status_expr} LIKE '%return%') AS _is_valid_order,
          ({status_expr} LIKE '%hủy%' OR {status_expr} LIKE '%huỷ%' OR {status_expr} LIKE '%cancel%') AS _is_cancelled,
          ({status_expr} LIKE '%trả%' OR {status_expr} LIKE '%return%') AS _is_returned,
          {customer_expr} AS _customer, {cust_expr} AS _customer_id, {name_expr} AS _product,
          {qty_expr} AS _qty, {price_expr} AS _price,
          {amount_expr} AS _amount, {cost_expr} AS _cost,
          {base_qty_expr} AS _base_qty,
          {debt_expr} AS _debt,
          {pm_expr} AS _payment_method,
          {channel_expr} AS _channel,
          {cat_expr} AS _category,
          {k_group_expr} AS _customer_group,
          {order_total_expr} AS _order_total,
          {paid_expr} AS _paid
        FROM don_hang d JOIN dedup_ct c ON CAST(d.{qi(oid)} AS VARCHAR)=CAST(c.{qi(detail_oid)} AS VARCHAR)
        {join_product} {join_customer}
        """
        self.duckdb_conn.execute(sql)
        self.tables["sales"] = self.duckdb_conn.execute("SELECT * FROM sales").df()

    def _unify_excel_pos(self, hd_table: str, ct_tables: List[str]) -> bool:
        def pick(table, candidates, required=False):
            df = self.tables.get(table, pd.DataFrame())
            cols = list(df.columns)
            for c in candidates:
                if c in cols:
                    if len(df) > 0 and df[c].notna().sum() > 0:
                        return c
            for c in candidates:
                if c in cols:
                    return c
            if required:
                raise KeyError(f"Missing {table} column; tried {candidates}")
            return None

        def qi(name):
            return '"' + str(name).replace('"', '""') + '"'

        oid = pick(hd_table, ["ma_hoa_don", "order_id", "ma_don", "mahoadon", "so_hd", "so_ct"], True)
        ddate = pick(hd_table, ["thoi_gian", "ngay_ban", "ngay", "ngay_hd", "ngay_lap", "ngay_tao", "date"], True)
        hour_cols = [c for c in self.tables.get(hd_table, pd.DataFrame()).columns if c.startswith("__hour_") and self.tables.get(hd_table)[c].notna().sum() > 0]
        if hour_cols:
            hd_df = self.tables.get(hd_table)
            varied_hour_cols = [c for c in hour_cols if hd_df[c].nunique() > 1]
            if f"__hour_{ddate}" in varied_hour_cols:
                hour_col = f"__hour_{ddate}"
            elif varied_hour_cols:
                hour_col = varied_hour_cols[0]
            elif f"__hour_{ddate}" in hour_cols:
                hour_col = f"__hour_{ddate}"
            else:
                hour_col = hour_cols[0]
        else:
            hour_col = None
        status = pick(hd_table, ["trang_thai", "tinh_trang", "status", "ket_qua"])
        customer = pick(hd_table, ["khach_hang", "ten_kh", "ten_khach", "ma_kh", "ma_kh_mua", "ma_khach_hang"])
        debt = pick(hd_table, ["con_no", "con_lai", "cong_no", "du_no"])
        total = pick(hd_table, ["tong_sau_giam_gia", "tong_tien_hang", "tong_tien", "tong_cong", "thanh_tien"])
        paid = pick(hd_table, ["khach_da_tra", "da_thu", "da_tra", "khach_tra"])
        payment_method = pick(hd_table, ["phuong_thuc_thanh_toan", "phuong_thuc_tt", "hinh_thuc_tt", "pttt", "httt"])
        channel = pick(hd_table, ["kenh_ban", "channel", "kenh", "nguon_don", "loai_ban"])
        seller = pick(hd_table, ["nguoi_ban", "ma_nv_ban", "nhan_vien", "nhan_vien_ban", "ma_nv", "id_nv", "staff", "seller", "thu_ngan"])

        if len(ct_tables) == 1:
            ct_table_ref = f"(SELECT DISTINCT * FROM {qi(ct_tables[0])})"
            ct_sample = ct_tables[0]
        else:
            union_parts = [f"SELECT * FROM {qi(t)}" for t in ct_tables]
            ct_table_ref = f"(SELECT DISTINCT * FROM ({' UNION ALL '.join(union_parts)}))"
            ct_sample = ct_tables[0]

        detail_oid = pick(ct_sample, ["ma_hoa_don", "ma_giao_dich", "order_id", "ma_don", "mahoadon", "ma_don_hang"], True)
        product_id = pick(ct_sample, ["ma_hang", "ma_sp", "id_sp", "ma_san_pham", "sku"])
        prod_name = pick(ct_sample, ["ten_hang", "ten_sp", "san_pham", "chi_tiet_hang", "mon"])
        qty = pick(ct_sample, ["so_luong", "slg", "sl", "so_luong_quy_doi", "sl_quy_doi"], True)
        price = pick(ct_sample, ["don_gia", "gia_niem_yet", "gia_ban", "don_gia_d", "gia"])
        amount = pick(ct_sample, ["thanh_tien", "amount", "tien_ban", "tri_gia", "ttien"])
        cost = pick(ct_sample, ["gia_von_luc_ban", "gia_von", "tien_von"])
        base_qty = pick(ct_sample, ["so_luong_quy_doi", "sl_quy_doi", "sl_co_ban", "so_luong", "sl"])
        unit_col = pick(ct_sample, ["don_vi_tinh", "dvi", "don_vi", "dvt"])

        sp_table = next((t for t in ["danhsachsanpham", "san_pham", "danh_sach_hang_hoa", "banhang_hanghoa"] if t in self.tables), None)
        sp_id = pick(sp_table, ["sku", "ma_hang", "ma_sp", "ma_hang_hoa", "ma_san_pham"]) if sp_table else None
        sp_name = pick(sp_table, ["ten_hang", "ten_sp", "san_pham", "mon", "ten_hang_hoa", "ten_san_pham"]) if sp_table else None

        k_table = next((t for t in ["danhsachkhachhang", "khach_hang", "danh_sach_khach_hang", "banhang_khachhang"] if t in self.tables), None)
        k_id = pick(k_table, ["customer_id", "ma_khach_hang", "ma_kh", "ma_kh_mua", "ma_khach", "makhachhang"]) if k_table else None
        k_name = pick(k_table, ["ten_khach_hang", "ten_kh", "ten_khach", "khach_hang_ten", "tengoi"]) if k_table else None
        k_group = pick(k_table, ["hang", "nhom", "nhom_khach", "nhom_khach_hang", "loai_khach", "loai_hinh_khach", "hang_khach", "phan_loai"]) if k_table else None
        hd_cust_id = pick(hd_table, ["ma_kh_mua", "ma_khach_hang", "ma_kh", "customer_id", "makhachhang", "ma_khach"])

        th_table = next((t for t in ["banhang_thuoc", "danhsachthuoc"] if t in self.tables), None)
        th_id = pick(th_table, ["ma_hh", "ma_sku", "ma_sp"]) if th_table else None
        th_act = pick(th_table, ["hoat_chat"]) if th_table else None

        status_expr = f"LOWER(CAST(hd.{qi(status)} AS VARCHAR))" if status else "''"
        cust_expr = f"CAST(hd.{qi(customer)} AS VARCHAR)" if customer else "NULL"
        join_product = f"LEFT JOIN {qi(sp_table)} sp ON CAST(ct.{qi(product_id)} AS VARCHAR)=CAST(sp.{qi(sp_id)} AS VARCHAR)" if sp_table and product_id and sp_id else ""
        if k_table and hd_cust_id and k_id:
            join_customer = f"LEFT JOIN {qi(k_table)} k ON CAST(hd.{qi(hd_cust_id)} AS VARCHAR)=CAST(k.{qi(k_id)} AS VARCHAR)"
        elif k_table and customer and k_name:
            join_customer = f"LEFT JOIN {qi(k_table)} k ON CAST(hd.{qi(customer)} AS VARCHAR)=CAST(k.{qi(k_name)} AS VARCHAR)"
        else:
            join_customer = ""
        join_thuoc = f"LEFT JOIN {qi(th_table)} th ON CAST(ct.{qi(product_id)} AS VARCHAR)=CAST(th.{qi(th_id)} AS VARCHAR)" if th_table and product_id and th_id else ""

        prod_expr = f"COALESCE(CAST(sp.{qi(sp_name)} AS VARCHAR), CAST(ct.{qi(prod_name)} AS VARCHAR), CAST(ct.{qi(product_id)} AS VARCHAR))" if join_product and sp_name and prod_name else (f"COALESCE(CAST(ct.{qi(prod_name)} AS VARCHAR), CAST(ct.{qi(product_id)} AS VARCHAR))" if prod_name else (f"CAST(sp.{qi(sp_name)} AS VARCHAR)" if join_product and sp_name else "'Sản phẩm'"))
        customer_expr = f"COALESCE(CAST(k.{qi(k_name)} AS VARCHAR), {cust_expr}, 'Khách lẻ')" if join_customer and k_name else f"COALESCE({cust_expr}, 'Khách lẻ')"
        def clean_money(col_expr):
            return f"(CASE WHEN TRY_CAST({col_expr} AS DOUBLE) IS NOT NULL THEN TRY_CAST({col_expr} AS DOUBLE) ELSE TRY_CAST(REGEXP_REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(CAST({col_expr} AS VARCHAR), 'đ', ''), '₫', ''), '.', ''), ',', ''), '[^0-9-]', '', 'g') AS DOUBLE) END)"
        def clean_qty(col_expr):
            return f"TRY_CAST(REPLACE(CAST({col_expr} AS VARCHAR), ',', '.') AS DOUBLE)"

        amount_expr = clean_money(f"ct.{qi(amount)}") if amount else (f"{clean_qty(f'ct.{qi(qty)}')} * {clean_money(f'ct.{qi(price)}')}" if price else "0.0")
        qty_expr = clean_money(f"ct.{qi(qty)}")
        price_expr = clean_money(f"ct.{qi(price)}") if price else "0.0"
        cost_expr = clean_money(f"ct.{qi(cost)}") if cost else "0.0"
        debt_expr = clean_money(f"hd.{qi(debt)}") if debt else "0.0"
        order_total_expr = clean_money(f"hd.{qi(total)}") if total else amount_expr
        paid_expr = clean_money(f"hd.{qi(paid)}") if paid else "0.0"
        base_qty_expr = clean_money(f"ct.{qi(base_qty)}") if base_qty else qty_expr
        hour_expr = f"TRY_CAST(hd.{qi(hour_col)} AS DOUBLE)" if hour_col else "12.0"
        active_expr = f"CAST(th.{qi(th_act)} AS VARCHAR)" if join_thuoc and th_act else "NULL"
        unit_expr = f"CAST(ct.{qi(unit_col)} AS VARCHAR)" if unit_col else "''"
        sp_cat = pick(sp_table, ["nhom_hang3_cap", "nhom_hang_3_cap", "nhom_hang", "danh_muc", "nhom", "loai_hang", "danhmuc", "category", "phan_loai"]) if sp_table else None
        if not sp_cat and sp_table and sp_table in self.tables:
            sp_cat = next((c for c in self.tables[sp_table].columns if any(k in c.lower() for k in ["nhom", "danh_muc", "category", "phan_loai"])), None)
        cat_expr = f"COALESCE(CAST(sp.{qi(sp_cat)} AS VARCHAR), '')" if sp_table and sp_cat else "''"

        sql = f"""
        CREATE OR REPLACE VIEW sales AS
        WITH combined_detail AS {ct_table_ref}
        SELECT
          CAST(ct.{qi(detail_oid)} AS VARCHAR) AS _order_id,
          CAST(hd.{qi(ddate)} AS VARCHAR) AS _order_date,
          {hour_expr} AS _order_hour,
          CASE WHEN {status_expr} LIKE '%hủy%' OR {status_expr} LIKE '%huỷ%' OR {status_expr} LIKE '%cancel%' OR {status_expr} LIKE '%không giao%' THEN 'huỷ'
               WHEN {status_expr} LIKE '%trả%' OR {status_expr} LIKE '%return%' OR {status_expr} LIKE '%đổi trả%' THEN 'trả hàng' ELSE 'hoàn thành' END AS _status,
          NOT ({status_expr} LIKE '%hủy%' OR {status_expr} LIKE '%huỷ%' OR {status_expr} LIKE '%cancel%' OR {status_expr} LIKE '%không giao%' OR {status_expr} LIKE '%trả%' OR {status_expr} LIKE '%return%' OR {status_expr} LIKE '%đổi trả%') AS _is_valid_order,
          ({status_expr} LIKE '%hủy%' OR {status_expr} LIKE '%huỷ%' OR {status_expr} LIKE '%cancel%' OR {status_expr} LIKE '%không giao%') AS _is_cancelled,
          ({status_expr} LIKE '%trả%' OR {status_expr} LIKE '%return%' OR {status_expr} LIKE '%đổi trả%') AS _is_returned,
          {customer_expr} AS _customer, {cust_expr} AS _customer_id, {prod_expr} AS _product,
          {qty_expr} AS _qty, {price_expr} AS _price,
          {amount_expr} AS _amount, {cost_expr} AS _cost,
          {base_qty_expr} AS _base_qty,
          {debt_expr} AS _debt,
          {f"CAST(hd.{qi(payment_method)} AS VARCHAR)" if payment_method else "''"} AS _payment_method,
          {f"CAST(hd.{qi(channel)} AS VARCHAR)" if channel else "''"} AS _channel,
          {f"CAST(hd.{qi(seller)} AS VARCHAR)" if seller else "''"} AS _seller,
          {cat_expr} AS _category,
          {f"COALESCE(CAST(k.{qi(k_group)} AS VARCHAR), '')" if join_customer and k_group else "''"} AS _customer_group,
          {order_total_expr} AS _order_total,
          {paid_expr} AS _paid,
          {active_expr} AS _active_ingredient,
          {unit_expr} AS _unit
        FROM combined_detail ct
        JOIN {qi(hd_table)} hd ON CAST(ct.{qi(detail_oid)} AS VARCHAR) = CAST(hd.{qi(oid)} AS VARCHAR)
        {join_product} {join_customer} {join_thuoc}
        """
        self.duckdb_conn.execute(sql)
        self.tables["sales"] = self.duckdb_conn.execute("SELECT * FROM sales").df()
        return True

    def _process_and_register(self, tbl_name: str, df: pd.DataFrame, sales_dfs: List[pd.DataFrame]):
        if df.empty or len(df.columns) < 2:
            return
        df.columns = [strip_accents(c) for c in df.columns]

        # Filter summary / subtotal rows early before downstream processing
        summary_mask = pd.Series(False, index=df.index)
        for col in df.columns:
            if df[col].dtype == object or str(df[col].dtype).startswith("str"):
                summary_mask |= df[col].astype(str).str.contains(r'^\s*(?:t[oổ]ng|c[oộ]ng|total|grand\s*total)\b', case=False, regex=True)
        if summary_mask.any():
            df = df[~summary_mask].copy()

        # Text column blacklist that must NEVER be parsed as numbers
        text_cols = {"noi_dung", "ten_hang", "ten_sp", "san_pham", "mat_hang", "ten_khach", "khach_hang", "ghi_chu", "ly_do", "doi_tac", "tengoi", "diachi", "dia_chi", "email", "sdt", "dien_thoai"}

        # Auto-parse currency and numeric strings into floats for analytical queries
        for col in df.columns:
            if col in text_cols or any(k in col for k in ["ten_", "san_pham", "noi_dung", "mat_hang"]):
                continue
            if any(k in col for k in ['don_gia', 'gia_ban', 'gia_von', 'gia_tri', 'tien', 'doanh_thu', 'chi_phi', 'cong_no', 'so_no', 'tien_no', 'so_luong', 'chiet_khau', 'tong', 'amount']) or col in ['gia', 'sl', 'sl_ban', 'sl_nhap', 'tong', 'amount']:
                if any(d in col for d in ['thoi_gian', 'ngay', 'date', 'gio']):
                    pass
                elif not pd.api.types.is_numeric_dtype(df[col]):
                    sample = df[col].dropna().astype(str).head(10)
                    if len(sample) > 0:
                        is_numeric_col = True
                        for s in sample:
                            s_clean = re.sub(r'[\d\s,.\-+đvndk]|(?:tr|trieu|triệu|nghin|nghìn)', '', s.lower())
                            if len(s_clean) > 3:
                                is_numeric_col = False
                                break
                        if is_numeric_col:
                            try:
                                df[col] = df[col].apply(parse_numeric)
                            except Exception:
                                pass
            elif (any(k in col for k in ['gio_tao_don', 'thoi_gian_tao', 'ngay_hd', 'ngay_dat', 'ngay_lap', 'ngay_ban', 'ngay_mua', 'ngay_tao', 'ngay_thang', 'ngay']) or ("ngay" in col and not any(x in col for x in ["sinh", "han", "hsd"])) or col in ["date", "thoi_gian"]):
                try:
                    parsed = df.apply(lambda row: parse_date_str(row[col], default_year=self._infer_year(row.get("_source_year")) or self._infer_year(row.get("_sheet")) or 2025), axis=1)
                    # Preserve hour before the date-only canonicalization below.
                    df[f"__hour_{col}"] = parsed.apply(lambda pair: pair[1])
                    df[col] = parsed.apply(lambda pair: pair[0] if pair[0] else None)
                except Exception:
                    pass

        self.tables[tbl_name] = df
        try:
            self.duckdb_conn.register(tbl_name, df)
        except Exception:
            pass

        cols_str = " ".join(df.columns)
        tbl_lower = tbl_name.lower()
        strong_sales_table_name = any(k in tbl_lower for k in ["banhang", "ban_hang", "sobanhang", "hoadon", "sales", "so_chi_tiet_ban_hang", "donhang_chitiet", "don_hang_chitiet", "chitiet_don", "chitietdon"])
        strong_sales_columns = (
            any(c in df.columns for c in ["thanh_tien", "ttien", "don_gia", "gia_don_vi", "gia_ban", "tong_tien", "gia_san_pham", "so_luong", "soluong", "so_luong_quy_doi", "sl_quy_doi", "sl"]) and
            any(c in df.columns for c in ["ten_hang", "ten_hang_hoa", "san_pham", "id_sp", "ma_hang", "ten_san_pham", "ngay", "ngayban", "ngay_dat_hang", "date"])
        )
        is_sales_table = strong_sales_table_name or strong_sales_columns
        # Exclude purchase order, catalog, reports, and auxiliary tables from being treated as sales
        aux_keywords = [
            "nhaphang", "nhap_hang", "chi_phi", "chiphi", "danhmuc", "danh_muc", "nhap",
            "phieuthu", "phieu_thu", "khachhang", "khach_hang", "hanghoa", "hang_hoa",
            "quydoi", "quy_doi", "donviquydoi", "don_vi_quy_doi", "lichsu", "lich_su",
            "banggia", "bang_gia", "baocao", "bao_cao", "ghitat", "ghi_tat",
            "so_no", "sono", "tra_gop", "tragop", "bao_hanh", "baohanh",
            "the_kho", "thekho", "ton_kho", "tonkho", "tra_hang", "trahang",
            "giaohang", "giao_hang", "sogiaohang", "so_giao_hang", "sohanno", "so_han_no",
            "bantheolo", "chitietlo", "donhang_lo", "lohang", "phongban", "dulieuxuat", "lo_1", "lo_2"
        ]
        if any(k in tbl_lower for k in aux_keywords) or tbl_lower.endswith("_lo") or "_lo_" in tbl_lower:
            is_sales_table = False

        if is_sales_table:
            sales_dfs.append(df)

    def _standardize_sales_table(self, df: pd.DataFrame):
        # Filter summary rows
        summary_mask = pd.Series(False, index=df.index)
        for col in df.columns:
            if df[col].dtype == object or str(df[col].dtype).startswith("str"):
                summary_mask |= df[col].astype(str).str.contains(r'^\s*(?:t[oổ]ng|c[oộ]ng|total|grand\s*total)\b', case=False, regex=True)
        if summary_mask.any():
            df = df[~summary_mask].copy()

        id_col = None
        date_col = None
        time_col = None
        status_col = None
        cust_col = None
        prod_col = None
        qty_col = None
        price_col = None
        amount_col = None
        cost_col = None

        for c in df.columns:
            if (any(k in c for k in ["don_so", "ma_don", "ma_hoa_don", "so_hd", "so_chung_tu", "madonhang", "mahoadon", "ma_don_hang", "ma_donhang", "ma_hd", "so_hoa_don", "ma_phieu", "so_phieu", "ma_bill", "so_phieu_thu"]) or c in ["hd", "stt", "id"]) and not id_col:
                id_col = c
            elif (any(k in c for k in ["gio_tao_don", "thoi_gian_tao", "ngay_hd", "ngay_dat", "ngay_lap", "ngay_ban", "ngay_mua", "ngay_tao", "ngay_thang", "ngay"]) or ("ngay" in c and not any(x in c for x in ["sinh", "han", "hsd"])) or c in ["date", "thoi_gian"]) and not date_col:
                date_col = c
            elif (any(k in c for k in ["gio_tao_don", "thoi_gian_tao", "gio_ban", "gio_lap", "gio_hd"]) or c in ["gio"]) and not time_col:
                time_col = c
            elif any(k in c for k in ["trang_thai", "tinh_trang", "status", "tinh_trang_don", "ket_qua", "ghi_chu_tt", "ghi_chu_trang_thai", "trang_thai_don"]) and not status_col:
                status_col = c
            elif (any(k in c for k in ["khach_hang_ten", "ten_khach", "khach_hang", "ma_khach", "doi_tac"]) or c in ["khach", "sdt"]) and not cust_col:
                cust_col = c
            elif (any(k in c for k in ["hang_ban", "hang_hoa", "san_pham", "mat_hang", "ten_hang", "ten_sp", "noi_dung", "mon", "tengoi", "ten_mon"]) or c in ["hang", "sp", "item", "product"]) and not prod_col:
                prod_col = c
            elif (any(k in c for k in ["so_luong", "sl_ban", "sl_le", "sl_sp", "so_luong_le", "sluong", "soluong", "so_lg"]) or c in ["sl", "slg"]) and not qty_col:
                qty_col = c
            elif (any(k in c for k in ["gia_1_dv", "don_gia", "gia_ban", "gia_san_pham", "gia_don_vi", "don_gia_ban"]) or c in ["gia", "dg"]) and not price_col:
                price_col = c
            elif any(k in c for k in ["thanh_tien_d", "thanh_tien", "tri_gia", "tien_ban", "tien", "tong", "amount"]) and not amount_col:
                amount_col = c
            elif any(k in c for k in ["gia_von_luc_ban", "gia_von", "tien_von"]) and not cost_col:
                cost_col = c

        # Secondary fallback for amount_col if line-level amount was not found
        if not amount_col:
            for c in df.columns:
                if (any(k in c for k in ["tong_tien", "tien_hang", "khach_phai_tra", "tong_thanh_toan"]) or c in ["tt", "tien"]) and not amount_col:
                    amount_col = c

        # If date_col was not found, check time_col
        if not date_col and time_col:
            date_col = time_col

        # Fill merged cells within an order only.  Global ffill leaks the previous
        # customer's status/name into the next order when that order has a blank cell.
        if id_col:
            df[id_col] = df[id_col].ffill()
            for col in [date_col, status_col, cust_col]:
                if col:
                    df[col] = df.groupby(id_col, dropna=False, sort=False)[col].ffill()

            # The rulebook says an identical duplicate line of the same order is
            # an export error and counts once.  Keep identical rows from different
            # orders because they are separate sales.
            raw_cols = [c for c in df.columns if not c.startswith("__") and c not in {"_sheet", "_source_file", "_source_year"}]
            df = df.drop_duplicates(subset=raw_cols, keep="first").copy()

        if date_col:
            def default_year(row):
                for field in ["_source_year", "_sheet", "_source_file"]:
                    if field in row and pd.notna(row[field]):
                        year = self._infer_year(row[field])
                        if year:
                            return year
                return 2025
            date_res = df.apply(lambda row: parse_date_str(row[date_col], default_year=default_year(row)), axis=1)
            df["_order_date"] = [r[0] for r in date_res]
            df["_order_hour"] = [r[1] for r in date_res]
            hidden_hour = f"__hour_{date_col}"
            if hidden_hour in df.columns:
                missing = df["_order_hour"].isna()
                df.loc[missing, "_order_hour"] = df.loc[missing, hidden_hour]
            if time_col and time_col in df.columns:
                def get_h(v):
                    if pd.isna(v):
                        return None
                    if hasattr(v, 'hour'):
                        return float(v.hour) + float(v.minute) / 60.0
                    return parse_date_str(v, default_year=2025)[1]
                t_hours = df[time_col].apply(get_h)
                has_t = t_hours.notna() & ((t_hours > 0) | (df["_order_hour"].isna()) | (df["_order_hour"] == 0.0))
                df.loc[has_t, "_order_hour"] = t_hours[has_t]
        else:
            df["_order_date"] = None
            df["_order_hour"] = None

        if status_col:
            df["_status"] = df[status_col].apply(canonical_status)
        else:
            df["_status"] = "hoàn thành"

        # Rulebook §1: Order with any return or cancel line drops entire order!
        seller_col = next((c for c in df.columns if any(k in c.lower() for k in ["nguoi_ban", "ma_nv_ban", "nhan_vien", "nhan_vien_ban", "ma_nv", "id_nv", "seller", "staff", "thu_ngan"])), None)
        df["_seller"] = df[seller_col].astype(str) if seller_col else ""

        if id_col:
            cancelled_orders = set(df[df["_status"].isin(["huỷ", "trả hàng", "đang giao"])][id_col].dropna().unique())
            completed_orders = set(df[df["_status"] == "hoàn thành"][id_col].dropna().unique())
            df["_is_valid_order"] = df[id_col].isin(completed_orders) & ~df[id_col].isin(cancelled_orders)
            df["_is_cancelled"] = df[id_col].isin(set(df[df["_status"] == "huỷ"][id_col].dropna().unique()))
            df["_is_returned"] = df[id_col].isin(set(df[df["_status"] == "trả hàng"][id_col].dropna().unique()))
            df["_order_id"] = df[id_col].astype(str)
        else:
            df["_is_valid_order"] = (df["_status"] == "hoàn thành")
            df["_is_cancelled"] = (df["_status"] == "huỷ")
            df["_is_returned"] = (df["_status"] == "trả hàng")
            df["_order_id"] = [f"ORD_{i}" for i in range(len(df))]

        df["_qty"] = df[qty_col].apply(parse_numeric) if qty_col else 1.0
        df["_price"] = df[price_col].apply(parse_numeric) if price_col else 0.0
        if amount_col:
            df["_amount"] = df[amount_col].apply(parse_numeric)
        else:
            df["_amount"] = df["_qty"] * df["_price"]

        df["_cost"] = df[cost_col].apply(parse_numeric) if cost_col else 0.0
        df["_product"] = df[prod_col].apply(normalize_text) if prod_col else "Sản phẩm"
        df["_customer"] = df[cust_col].apply(normalize_text) if cust_col else "Khách lẻ"
        df["_unit"] = df["don_vi_tinh"].apply(normalize_text) if "don_vi_tinh" in df.columns else (df["donvi"].apply(normalize_text) if "donvi" in df.columns else "")
        if "sl_dv_co_ban" in df.columns:
            df["_base_qty"] = df["sl_dv_co_ban"].apply(parse_numeric)
        elif "slquydoi" in df.columns:
            df["_base_qty"] = df["slquydoi"].apply(parse_numeric)
        elif "quy_ra_dv_le" in df.columns:
            df["_base_qty"] = df["quy_ra_dv_le"].apply(parse_numeric)
        elif "quy_doi" in df.columns:
            df["_base_qty"] = df["quy_doi"].apply(parse_numeric)
        else:
            df["_base_qty"] = df["_qty"]

        # Standardize debt, order total, and paid amount
        if "cong_no" in df.columns:
            df["_debt"] = df["cong_no"].apply(parse_numeric)
        elif "con_no" in df.columns:
            df["_debt"] = df["con_no"].apply(parse_numeric)
        else:
            df["_debt"] = 0.0

        if "tong_thanh_toan" in df.columns:
            df["_order_total"] = df["tong_thanh_toan"].apply(parse_numeric)
        elif "tong_cong" in df.columns:
            df["_order_total"] = df["tong_cong"].apply(parse_numeric)
        else:
            df["_order_total"] = df["_amount"]

        if "da_tra" in df.columns:
            df["_paid"] = df["da_tra"].apply(parse_numeric)
        else:
            df["_paid"] = df["_order_total"] - df["_debt"]

        self.tables["sales"] = df
        try:
            self.duckdb_conn.register("sales", df)
        except Exception:
            pass

    def _load_sqlite(self, db_path: Path):
        import sqlite3
        conn = sqlite3.connect(db_path)
        c = conn.cursor()
        c.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = [r[0] for r in c.fetchall()]
        for t in tables:
            df = pd.read_sql_query(f"SELECT * FROM '{t}'", conn)
            clean_t = strip_accents(t)
            self._process_and_register(clean_t, df, [])
            if clean_t != t:
                self.tables[t] = self.tables[clean_t]
                try:
                    self.duckdb_conn.register(t, self.tables[clean_t])
                except Exception:
                    pass
        conn.close()

        if "don_hang" in self.tables and "chi_tiet_don" in self.tables:
            sql_unify = """
            CREATE OR REPLACE VIEW sales AS
            WITH dedup_ct AS (
                SELECT DISTINCT mahoadon, sothutu, mahanghoa, sl, slquydoi, giadonvi, trigia, giavonlucban
                FROM chi_tiet_don
            )
            SELECT 
                d.mahoadon AS _order_id,
                d.ngaylap AS _order_date,
                12 AS _order_hour,
                CASE 
                    WHEN LOWER(d.tinhtrang) LIKE '%hủy%' OR LOWER(d.tinhtrang) LIKE '%huỷ%' OR LOWER(d.tinhtrang) = 'cancelled' THEN 'huỷ'
                    WHEN LOWER(d.tinhtrang) LIKE '%trả%' OR LOWER(d.tinhtrang) = 'returned' THEN 'trả hàng'
                    ELSE 'hoàn thành'
                END AS _status,
                CASE 
                    WHEN LOWER(d.tinhtrang) LIKE '%hủy%' OR LOWER(d.tinhtrang) LIKE '%huỷ%' 
                         OR LOWER(d.tinhtrang) LIKE '%trả%' OR LOWER(d.tinhtrang) IN ('cancelled', 'returned') THEN false
                    ELSE true
                END AS _is_valid_order,
                CASE WHEN LOWER(d.tinhtrang) LIKE '%hủy%' OR LOWER(d.tinhtrang) LIKE '%huỷ%' OR LOWER(d.tinhtrang) = 'cancelled' THEN true ELSE false END AS _is_cancelled,
                CASE WHEN LOWER(d.tinhtrang) LIKE '%trả%' OR LOWER(d.tinhtrang) = 'returned' THEN true ELSE false END AS _is_returned,
                COALESCE(k.tengoi, d.makhachhang, 'Khách lẻ') AS _customer,
                COALESCE(sp.tengoi, c.mahanghoa) AS _product,
                COALESCE(sp.danhmuc, '') AS _category,
                COALESCE(d.manhanvien, '') AS _seller,
                COALESCE(d.kenhbanhang, '') AS _channel,
                COALESCE(d.phuongthuctt, '') AS _payment_method,
                COALESCE(c.slquydoi, c.sl, 1) AS _qty,
                COALESCE(c.giadonvi, 0) AS _price,
                COALESCE(c.trigia, c.sl * c.giadonvi, 0) AS _amount,
                COALESCE(c.giavonlucban, 0) AS _cost
            FROM don_hang d
            JOIN dedup_ct c ON d.mahoadon = c.mahoadon
            LEFT JOIN san_pham sp ON c.mahanghoa = sp.mahanghoa
            LEFT JOIN khach_hang k ON d.makhachhang = k.makhachhang
            """
            try:
                self.duckdb_conn.execute(sql_unify)
                self.tables["sales"] = self.duckdb_conn.execute("SELECT * FROM sales").df()
                legacy_sales = self.tables["sales"].copy()
                # Keep the contest-tested legacy sales view for revenue/product
                # semantics, while retaining a richer canonical view for debt
                # and customer-ID queries.
                try:
                    self._unify_csv_pos()
                    self.tables["sales_canonical"] = self.tables["sales"].copy()
                    for col in ["_debt", "_payment_method", "_channel", "_category", "_customer_group", "_order_total", "_paid", "_customer_id", "_base_qty"]:
                        if col in self.tables["sales_canonical"].columns and col not in legacy_sales.columns:
                            legacy_sales[col] = self.tables["sales_canonical"][col]
                    self.tables["sales"] = legacy_sales
                    self.duckdb_conn.register("sales", self.tables["sales"])
                except Exception:
                    self.tables["sales"] = legacy_sales
            except Exception as e:
                pass

_WORKSPACE_CACHE: Dict[str, BusinessWorkspace] = {}

def get_workspace(biz_id: str, is_test: bool = False) -> BusinessWorkspace:
    key = f"{biz_id}_{is_test}"
    if key not in _WORKSPACE_CACHE:
        data_dir = DATA_TEST_DIR / "data" if is_test else DATA_TRAIN_DIR / "data"
        _WORKSPACE_CACHE[key] = BusinessWorkspace(biz_id, data_dir)
    return _WORKSPACE_CACHE[key]
