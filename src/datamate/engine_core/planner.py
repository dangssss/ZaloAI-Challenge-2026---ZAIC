import re
from typing import Any, Optional, Tuple, List
import pandas as pd
from datamate.engine_core.temporal import TemporalEngine
from datamate.engine_core.ingestion import BusinessWorkspace, strip_accents, parse_numeric

WALK_IN_CUSTOMERS = {
    'khach_le', 'khach_vãng_lai', 'khach_vang_lai', 'kl', 'le', 'le_', 'vang_lai', 'vl', 'khach_le_vl', 'khach_hang_le'
}

def detect_expected_type(question: str) -> str:
    q_clean = strip_accents(question.lower())
    # Normalize common Vietnamese telex typos in SME questions
    q_clean = (
        q_clean.replace('ngayf', 'ngay')
               .replace('thangs', 'thang')
               .replace('mooix', 'moi')
               .replace('quys', 'quy')
               .replace('trawm', 'tram')
               .replace('luwowtj', 'luot')
               .replace('quaan', 'quan')
               .replace('cuwar', 'cua')
               .replace('hoom', 'hom')
               .replace('ddown', 'don')
               .replace('ddoanh', 'doanh')
               .replace('neen', 'nen')
               .replace('dthu', 'doanh_thu')
               .replace('d/thu', 'doanh_thu')
    )
    qc_words = q_clean.replace('_', ' ')

    # 1. Unanswerable obvious features (address, feedback, reviews, subjective staff evaluation, demographics)
    if any(k in q_clean for k in [
        'dia_chi', 'nha_o', 'tuyen_duong', 'danh_gia', 'yeu_thich_nhat', 'khen_',
        'than_thien', 'than thien', 'vui_ve', 'vui ve', 'de_thuong', 'de thuong',
        'nhiet_tinh', 'nhiet tinh', 'chuyen_nghiep', 'hai_long', 'ngoan_nhat',
        'khach_nu', 'khach_nam', 'gioi_tinh', 'nam_gioi', 'nu_gioi', 'do_tuoi', 'tuoi_tac'
    ]):
        return 'unanswerable'
    if re.search(r'\b(?:o|tai)\s+duong\s+[a-z]', qc_words) and not any(w in q_clean for w in ['duong_den', 'duong_bien_hoa', 'duong_cat']):
        return 'unanswerable'

    # 2. Table
    if any(k in q_clean for k in [
        'cho_bang', 'bang_3', 'bang_5', 'bang_hoa_hong', 'kem_so_tien', 
        'moi_nguoi_con_no', 'kem_so_no', 'so_no_cua_tung_nguoi', 'xep_tien_giam_dan',
        'moi_nguoi_bao_nhieu', 'moi_nguoi_con_bao_nhieu', 'va_so_no', 'kem_theo_so_no'
    ]):
        return 'table'

    # 3. Boolean
    if any(k in q_clean for k in ['tang_lien_tuc', 'luon_cao_hon', 'luon_thap_hon', 'co_tang_khong', 'co_phai_thang', 'luon_hon', 'co_luon_hon']):
        return 'boolean'
    if re.search(r'\bco\s+phai\b', qc_words):
        return 'boolean'
    if re.search(r'\bco\b.*\b(?:khong|k|chua|hong|ko)\b', qc_words) and not any(w in q_clean for w in ['bao_nhieu', 'bao_nhiu', 'bnhiu', 'nhiu', 'may', 'may_mon', 'may_ngay', 'may_khach', 'bao_nhieu_mat_hang', 'bao_nhiu_mat_hang', 'may_mat_hang']):
        return 'boolean'

    # 4. Date
    if any(k in q_clean for k in ['ngay_nao', 'hom_nao', 'thoi_diem_nao', 'thang_nao', 'khi_nao', 'han_dung_ngay_nao', 'han_dung_la_ngay_nao']):
        return 'date'
    if re.search(r'\b(?:ngay|hom|thang|khi)\s+(?:nao|may|bao_nhieu)\b', qc_words):
        return 'date'

    # 5. Percent (Checked carefully before generic number/money)
    is_percent_intent = False
    if any(k in q_clean for k in ['phan_tram', 'ti_le', 'ty_le', 'tang_hay_giam_bao_nhieu', 'tang_giam_bao_nhieu']):
        is_percent_intent = True
    elif '%' in question:
        if not re.search(r'\d+[,.]\d+%', question) or re.search(r'\b(?:bao_nhieu|bnhiu|may|nhieu)\s*%', qc_words) or re.search(r'%\s*(?:so_voi|tong_doanh_thu|don_bi_huy|dthu)', qc_words):
            is_percent_intent = True
    elif ('so_voi_thang_truoc' in q_clean or 'so_voi_cung_ky' in q_clean) and any(w in q_clean for w in ['tang', 'giam', 'thay_doi', 'bao_nhieu']):
        is_percent_intent = True
    
    # Exception: product name containing % (e.g. Otrivin 0,1%) where question asks unit count
    if is_percent_intent and re.search(r'\d+[,.]\d+%', question) and re.search(r'\b(?:bao_nhieu|bnhiu|may)\s+(?:chai|lon|kg|hop|vien|goi|cai|chiec|khach|don)\b', qc_words):
        is_percent_intent = False

    if is_percent_intent:
        return 'percent'

    # 6. Check if question asks for dual items or multi-period lists
    if any(k in q_clean for k in ['chan_va_may', 'chan_va_mays', 'hop_chan', 'vien_le', 'cai_le', 'lon_le', 'may_hop_chan']):
        return 'list'
    if re.search(r'm[aá]y\s+\w+\s+ch[aẵ]n.*m[aá]y\s+\w+\s+l[eẻ]', qc_words):
        return 'list'
    if any(k in q_clean for k in ['moi_thang', 'tu_thang_cu_den_thang_moi', 'moi_loai_bao_nhieu', 'lan_luot', 'lan_luowtj', 'moi_ben_bao_nhieu', 'chia_theo_tuoi_no', 'theo_tuoi_no', 'phan_tuoi_no']):
        return 'list'

    # 7. Check if asking for money or count or price (UNLESS explicitly asking to list 'liet ke' / 'danh sach')
    is_asking_to_list = any(k in q_clean for k in ['liet_ke', 'danh_sach'])
    is_asking_money_or_qty = False
    if not is_asking_to_list:
        is_asking_money_or_qty = any(w in q_clean for w in [
            'bao_nhieu_tien', 'thu_ve', 'doanh_thu', 'don_gia', 'gia_bao_nhieu', 'tieenf', 
            'tong_tien', 'tien_ban', 'kiem_duoc', 'thu_duoc_total', 'total_bn_tien', 'tong_doanh_thu',
            'bao_nhieu_kg', 'bnhiu_kg', 'may_kg', 'may_chai', 'may_hop', 'may_goi', 'may_lon',
            'bao_nhieu_don', 'may_don', 'so_don', 'so_luong_don', 'binh_quan', 'trung_binh'
        ])
        if re.search(r'\b(?:bao_nhieu|bnhiu|may)\s+(?:chai|lon|kg|hop|vien|goi|cai|chiec|khach|don|mat_hang|mat hang|mon|san_pham|san pham|loai|nguoi|ngay)\b', qc_words):
            is_asking_money_or_qty = True

    # If asking "là ai" or "ai là" or "ai mua..." or "khách nào", it is asking for ENTITY NAMES, NOT money/counts!
    if any(k in q_clean for k in ['la_ai', 'la_nhung_ai', 'nhung_ai', 'ai_la', 'khach_nao', 'nhung_khach_nao', 'nhan_vien_nao', 'nguoi_ban_nao', 'ai_mua', 'ai_chi', 'ai_ban', 'ai_co']) or re.search(r'\bai\s+(?:la|co|mua|ban|chi|tieu)\b', qc_words) or (any(k in q_clean for k in ['nhan_vien', 'nguoi_ban']) and any(k in q_clean for k in ['nao', 'ai', 'nhat'])):
        if not any(k in q_clean for k in ['bao_nhieu_tien', 'thu_ve_bao_nhieu', 'bao_nhieu_don', 'may_don', 'bao_nhieu_khach']):
            is_asking_money_or_qty = False

    # 8. List vs String vs Number
    if not is_asking_money_or_qty:
        m_top = re.search(r'\btop\s*(\d+)\b', qc_words)
        if m_top and 1 < int(m_top.group(1)) <= 50:
            return 'list'
        m_k = re.search(r'\b(\d+)\s*(?:mat_hang|mat hang|mon|san_pham|san pham|hang|khach|sp|tho|xe)\b', qc_words)
        if m_k and 1 < int(m_k.group(1)) <= 50:
            return 'list'
        if any(k in q_clean for k in ['liet_ke', 'danh_sach', 'nhung_mat_hang', 'cac_mat_hang', 'nhung_mon', 'nhung_khach', 'nhung_ai', 'nhung_sp_nao']):
            return 'list'

        # Singular entity -> String vs List
        has_superlative = any(k in q_clean for k in ['nhat', 'nhut', 'dau_tien', 'cuoi_cung', 'lon_nhat', 'cao_nhat', 'thap_nhat', 'it_nhat', 'nhieu_nhat'])
        if any(k in q_clean for k in ['ai_mua_nhieu_nhat', 'ai_chi_nhieu_tien_nhat', 'ban_gioi_nhat', 'chay_nhat', 'ban_chay_nhat', 'la_gi', 'la_ai', 'ai_la']):
            return 'string'
        if any(k in q_clean for k in [
            'khach_nao', 'khach_hang_nao', 
            'hang_nao', 'mon_nao', 'san_pham_nao', 'mat_hang_nao', 'sp_nao', 'tho_nao', 'xe_nao',
            'nhan_vien_nao', 'nguoi_ban_nao', 'ai_ban', 'ai_la_nguoi_ban',
            'ncc_nao', 'nha_cung_cap_nao'
        ]) or re.search(r'\bai\s+(?:la|co|mua|ban|chi|tieu)\b', qc_words) or (any(k in q_clean for k in ['nhan_vien', 'nguoi_ban']) and any(k in q_clean for k in ['nao', 'ai', 'nhat'])):
            if has_superlative or any(k in q_clean for k in ['1', 'mot']):
                return 'string'
            return 'list'

    return 'number'

def extract_top_k(q_clean: str) -> int:
    qc = q_clean.replace('_', ' ')
    m = re.search(r'(?:top\s*)?(\d+)\s*(?:mat_hang|mat hang|mon|san_pham|san pham|hang|khach|sp|thợ|tho|xe)', qc)
    if m:
        try:
            val = int(m.group(1))
            if 1 <= val <= 50:
                return val
        except ValueError:
            pass
    m_top = re.search(r'\btop\s*(\d+)\b', qc)
    if m_top:
        try:
            val = int(m_top.group(1))
            if 1 <= val <= 50:
                return val
        except ValueError:
            pass
    return 3

class SemanticPlanner:
    def __init__(self, temporal_engine: Optional[TemporalEngine] = None, llm_client: Optional[Any] = None):
        self.temporal_engine = temporal_engine or TemporalEngine()
        self.llm_client = llm_client

    def _enforce_type_guard(self, answer_type: str, raw_val: Any, confidence: float, reason: Optional[str], expected_type: str, ws: Optional[BusinessWorkspace] = None, question_text: str = "") -> Tuple[str, Any, float, Optional[str]]:
        if answer_type != "unanswerable" and answer_type != "abstain":
            if expected_type == "date" and answer_type != "date":
                return "abstain", None, 0.0, f"Type mismatch: expected date but got {answer_type}"
            elif expected_type == "percent" and answer_type != "percent":
                return "abstain", None, 0.0, f"Type mismatch: expected percent but got {answer_type}"
            elif expected_type == "boolean" and answer_type != "boolean":
                return "abstain", None, 0.0, f"Type mismatch: expected boolean but got {answer_type}"
            elif expected_type == "table" and answer_type != "table":
                return "abstain", None, 0.0, f"Type mismatch: expected table but got {answer_type}"
            elif expected_type == "list":
                if answer_type == "string" and raw_val is not None:
                    answer_type = "list"
                    raw_val = [raw_val]
                elif answer_type != "list":
                    return "abstain", None, 0.0, f"Type mismatch: expected list but got {answer_type}"
        # DPC & Boundary Sanity Guard
        from datamate.engine_core.verifier import DPCVerifier
        if ws is None:
            return answer_type, raw_val, confidence, reason
        verifier = DPCVerifier(ws)
        answer_type, raw_val, confidence, s_err = verifier.sanity_check(answer_type, raw_val, confidence, question_text)
        if s_err:
            reason = f"{reason or ''} [{s_err}]".strip()

        return answer_type, raw_val, confidence, reason

    def plan_and_execute(self, question: str, as_of_date: str, ws: BusinessWorkspace) -> Tuple[str, Any, float, Optional[str]]:
        """
        Returns (answer_type, raw_value, confidence, reason)
        """
        q_raw = question.strip()
        q_lower = q_raw.lower()
        q_clean = strip_accents(q_lower).replace('ngayf', 'ngay').replace('thangs', 'thang').replace('mooix', 'moi').replace('quys', 'quy').replace('trawm', 'tram').replace('luwowtj', 'luot').replace('quaan', 'quan').replace('cuwar', 'cua').replace('hoom', 'hom').replace('ddown', 'don').replace('ddoanh', 'doanh').replace('neen', 'nen').replace('dthu', 'doanh_thu').replace('d/thu', 'doanh_thu').replace('nhaats', 'nhat').replace('nhaat', 'nhat').replace('nhats', 'nhat').replace('ddieenj', 'dien')
        expected_type = detect_expected_type(q_raw)
        
        # 1. Check obvious Unanswerable patterns
        if any(k in q_clean for k in ['quan_nao', 'huyen_nao', 'tinh_nao', 'thanh_pho_nao', 'o_huyen']) or (re.search(r'\bquận\b|\bhuyện\b|\bthị xã\b', q_raw.lower()) and not any(k in q_clean for k in ['duong_den', 'duong_bien_hoa', 'duong_cat'])) or re.search(r'\b(?:o|tai)\s+quan\b', q_clean):
            all_cols = ' '.join([c for tbl in ws.tables.values() for c in tbl.columns]).lower()
            if not any(k in all_cols for k in ['quan', 'huyen', 'district', 'city']):
                return 'unanswerable', None, 0.95, 'Dữ liệu không có thông tin quận/huyện'

        if any(k in q_clean for k in ['khach_hang_nu', 'khach_nu', 'khach_nam', 'gioi_tinh', 'nam_gioi', 'nu_gioi']):
            all_cols = ' '.join([c for tbl in ws.tables.values() for c in tbl.columns]).lower()
            if not any(k in all_cols for k in ['gioi_tinh', 'gender', 'sex']):
                return 'unanswerable', None, 0.95, 'Dữ liệu không có thông tin giới tính khách hàng'

        if any(k in q_clean for k in ['ly_do', 'nguyen_nhan', 'tai_sao', 'vi_sao']) and any(k in q_clean for k in ['huy', 'tra_hang', 'khong_mua']):
            all_cols = ' '.join([c for tbl in ws.tables.values() for c in tbl.columns]).lower()
            if not any(k in all_cols for k in ['ly_do', 'nguyen_nhan', 'reason']):
                return 'unanswerable', None, 0.95, 'Dữ liệu không lưu trữ lý do huỷ/trả đơn'

        if expected_type == "unanswerable" or any(k in q_clean for k in ["khen", "danh_gia", "yeu_thich_nhat", "lanh_nghe", "dia_chi", "nha_o", "tuyen_duong"]):
            table_cols = " ".join([c for tbl in ws.tables.values() for c in tbl.columns])
            if not any(k in table_cols for k in ["danh_gia", "dia_chi", "review"]):
                return "unanswerable", None, 0.95, "Dữ liệu không có thông tin này"

        # LitE-SQL Schema Guard for Non-existent Tables
        # Purchase queries
        if any(k in q_clean for k in ["nhap_hang", "tien_nhap", "phieu_nhap", "mua_hang", "nhap_kho", "tong_tien_nhap"]):
            has_purchase = any(
                tbl in ws.tables or
                ("nhap" in strip_accents(tbl).lower() and not any(x in strip_accents(tbl).lower() for x in ["ban", "sales"]))
                for tbl in ["phieu_nhap", "chi_tiet_nhap", "nhap_hang", "mua_hang", "danhsachnhaphang", "danhsachchitietnhaphang"]
            )
            if not has_purchase:
                has_purchase = any("nhap" in strip_accents(tbl).lower() for tbl in ws.tables)
            if not has_purchase:
                return "unanswerable", None, 0.95, "Dữ liệu doanh nghiệp không có sổ nhập hàng / phiếu nhập"

        # Inventory queries
        if any(k in q_clean for k in ["ton_kho", "the_kho", "con_lai_trong_kho", "trong_kho_con", "gia_tri_hang_con_trong_kho", "hang_con_trong_kho", "con_lai_may", "con_may_lon", "con_may_hop", "con_may_chai", "ton_bao_nhieu"]):
            has_inventory = any(tbl in ws.tables for tbl in ["ton_kho", "the_kho", "lo_hang", "so_kho", "thekho", "tonkho", "baocaotonkho", "baocao_tonkho"]) or any(any(k in strip_accents(tbl).lower() for k in ["tonkho", "baocaoton", "lohang", "thekho"]) for tbl in ws.tables)
            if not has_inventory:
                return "unanswerable", None, 0.95, "Dữ liệu doanh nghiệp không có sổ kho / thẻ kho / tồn kho"

        # Debt queries
        if any(k in q_clean for k in ["cong_no", "so_no", "con_no", "tra_gop", "con_phai_thu"]):
            has_debt = any(tbl in ws.tables for tbl in ["so_no", "cong_no", "tra_gop", "sono", "congno", "chitietcongno", "danhsachcongno"]) or any(any(k in strip_accents(tbl).lower() for k in ["congno", "sono", "tragop", "congno"]) for tbl in ws.tables) or any("_debt" in ws.tables[t].columns and ws.tables[t]["_debt"].sum() > 0 for t in ["sales", "sales_canonical"] if t in ws.tables) or ("soquy" in ws.tables) or ("thanh_toan" in ws.tables)
            if not has_debt:
                return "unanswerable", None, 0.95, "Dữ liệu doanh nghiệp không có theo dõi công nợ"

        # Domain-specific specialized solvers (P0 Execution)
        from datamate.engine_core.domain_solvers import PharmacySolver, RepairShopSolver, PhoneStoreSolver, MomBabySolver, DebtSolver, LotsSolver
        
        is_asking_purchase = any(k in q_clean for k in ["gia_nhap", "nhap_binh_quan", "gia_mua", "nhap_vao_gia", "binh_quan_mot_thung", "binh_quan_mot_hop", "binh_quan_mot_cay", "binh_quan_mot_lon", "binh_quan_mot_chai", "binh_quan_mot_bo"])
        is_asking_staff = any(k in q_clean for k in ["nguoi_ban", "nhan_vien", "seller"]) or bool(re.search(r'\b(NV\d{3,4})\b', q_raw, re.I))
        if not is_asking_purchase and not is_asking_staff:
            res_pharm = PharmacySolver.solve(q_clean, q_raw, as_of_date, ws)
            if res_pharm:
                return self._enforce_type_guard(*res_pharm, expected_type, ws, q_raw)

        res_repair = RepairShopSolver.solve(q_clean, q_raw, as_of_date, ws)
        if res_repair:
            return self._enforce_type_guard(*res_repair, expected_type, ws, q_raw)

        res_phone = PhoneStoreSolver.solve(q_clean, q_raw, as_of_date, ws)
        if res_phone:
            return self._enforce_type_guard(*res_phone, expected_type, ws, q_raw)

        res_mb = MomBabySolver.solve(q_clean, q_raw, as_of_date, ws)
        if res_mb:
            return self._enforce_type_guard(*res_mb, expected_type, ws, q_raw)

        res_debt = DebtSolver.solve(q_clean, q_raw, as_of_date, ws)
        if res_debt:
            return self._enforce_type_guard(*res_debt, expected_type, ws, q_raw)

        res_lots = LotsSolver.solve(q_clean, q_raw, as_of_date, ws)
        if res_lots:
            return self._enforce_type_guard(*res_lots, expected_type, ws, q_raw)

        # 2. Resolve time scope
        scope = self.temporal_engine.resolve(q_raw, as_of_date)
        
        # 3. Check data bounds
        try:
            date_bounds = ws.duckdb_conn.execute("SELECT MIN(_order_date), MAX(_order_date) FROM sales").fetchone()
            min_date, max_date = date_bounds[0], date_bounds[1]
        except Exception:
            min_date, max_date = None, None

        if min_date and max_date and scope.start_date:
            if scope.end_date < min_date or scope.start_date > max_date:
                return "unanswerable", None, 0.90, "Thời gian nằm ngoài khoảng dữ liệu có trong hệ thống"

        end_dt = f"{scope.end_date} 23:59:59" if (scope.end_date and len(str(scope.end_date)) == 10) else str(scope.end_date or "")
        date_filter = f"_order_date >= '{scope.start_date}' AND _order_date <= '{end_dt}'" if scope.start_date else "1=1" 
        if any(k in q_clean for k in ["thu_7_va_chu_nhat", "thu_bay_va_chu_nhat", "cuoi_tuan", "t7_cn", "thu_7_chu_nhat", "thu_bay_chu_nhat"]):
            date_filter += " AND dayofweek(CAST(_order_date AS DATE)) IN (0, 6)"

        if scope.shift in ("morning", "afternoon"):
            # Rulebook §2 defines a shift by "giờ tạo đơn". A shop that records no
            # hour cannot answer a shift question at all (§7): filtering on a
            # missing column would return 0 and a wrong answer costs a point.
            hours = ws.duckdb_conn.execute(
                "SELECT COUNT(DISTINCT CAST(_order_hour AS INT)) FROM sales WHERE _order_hour IS NOT NULL"
            ).fetchone()[0] or 0
            if hours <= 1:
                return "unanswerable", None, 0.90, "Shop không ghi giờ tạo đơn nên không chia được ca"
            if scope.shift == "morning":
                date_filter += " AND _order_hour >= 6 AND _order_hour < 14"
            else:
                date_filter += " AND _order_hour >= 14 AND _order_hour < 22"

        # Result placeholders
        answer_type = "abstain"
        raw_val = None
        confidence = 0.0
        reason = None

        # Reconciliation debt solver for SQLite POS (thanh_toan + don_hang) or Excel POS with cashbook (soquy + danhsachhoadon)
        if any(k in q_clean for k in ["cong_no", "con_no", "so_no", "con_phai_thu", "khach_con_no", "khach_no"]):
            try:
                # A. SQLite POS with thanh_toan
                if "don_hang" in ws.tables and "thanh_toan" in ws.tables:
                    dh = ws.tables["don_hang"]
                    tt = ws.tables["thanh_toan"]
                    end_d = str(scope.end_date)
                    d_col = next((c for c in dh.columns if any(k in c.lower() for k in ["ngaylap", "thoi_gian", "ngay"])), None)
                    tot_col = next((c for cand in ["tong_sau_giam_gia", "tong_tien_sau_giam", "tongthanhtoan", "tong_thanh_toan", "tong_sau_giam", "tong_tien", "tong_tien_hang"] for c in dh.columns if cand == c.lower() or cand in c.lower()), None)
                    c_col = next((c for c in dh.columns if any(k in c.lower() for k in ["makhachhang", "ma_kh", "khach_hang"])), None)
                    tt_dcol = next((c for c in tt.columns if any(k in c.lower() for k in ["ngay", "time"])), None)
                    tt_amtcol = next((c for c in tt.columns if any(k in c.lower() for k in ["sotienthu", "gia_tri", "so_tien", "tien"])), None)
                    tt_idcol = next((c for c in tt.columns if any(k in c.lower() for k in ["mahoadon", "ma_hoa_don", "order_id"])), None)
                    st_col = next((c for c in dh.columns if any(k in c.lower() for k in ["tinhtrang", "trang_thai"])), None)

                    if d_col and tot_col and tt_dcol and tt_amtcol and tt_idcol:
                        dh_dates = dh[d_col].astype(str).str.slice(0, 10)
                        v_dh = dh[dh_dates <= end_d].copy()
                        if st_col:
                            st = v_dh[st_col].astype(str).map(strip_accents).str.lower()
                            v_dh = v_dh[~st.str.contains("huy|cancel", regex=True, na=False)]
                        tt_dates = tt[tt_dcol].astype(str).str.slice(0, 10)
                        v_tt = tt[tt_dates <= end_d]
                        paid_m = v_tt.groupby(tt_idcol)[tt_amtcol].sum()
                        v_dh["_paid"] = v_dh["mahoadon"].map(paid_m).fillna(0)
                        v_dh["_tot"] = v_dh[tot_col].map(parse_numeric)
                        v_dh["_cur_debt"] = v_dh["_tot"] - v_dh["_paid"]
                        pm_col = next((c for c in dh.columns if any(k in c.lower() for k in ["phuongthuc", "phuong_thuc", "pttt", "httt"])), None)
                        if pm_col and any(v_dh[pm_col].astype(str).str.lower().str.contains("debt|no|ghi")):
                            v_dh = v_dh[v_dh[pm_col].astype(str).str.lower().str.contains("debt|no|ghi")]
                        pos_debt = v_dh[v_dh["_cur_debt"] > 0].copy()
                        walkins = pos_debt[c_col].map(lambda v: strip_accents(str(v)).lower() if pd.notna(v) else "").isin(WALK_IN_CUSTOMERS | {"khach le", "khach_vang_lai", "", "nan", "none"})
                        reg_debt = pos_debt[~walkins]
                        if any(k in q_clean for k in ["bao_nhieu_khach", "may_khach", "so_khach", "so_luong_khach"]) or ("khach" in q_clean and any(k in q_clean for k in ["bao_nhieu", "may", "so_"]) and not any(k in q_clean for k in ["tong_cong", "so_tien", "bao_nhieu_tien", "tien_no"])):
                            answer_type, raw_val, confidence = "number", int(reg_debt[c_col].nunique()), 0.95
                            reason = "SQLite POS reconciliation debt customer count"
                        elif any(k in q_clean for k in ["tong", "bao_nhieu_tien", "so_tien", "cong_no", "so_no", "tien_no"]):
                            answer_type, raw_val, confidence = "number", int(round(reg_debt["_cur_debt"].sum())), 0.95
                            reason = "SQLite POS reconciliation debt sum"

                # B. Excel POS with soquy cashbook
                elif "danhsachhoadon" in ws.tables and "soquy" in ws.tables:
                    hd = ws.tables["danhsachhoadon"]
                    sq = ws.tables["soquy"]
                    end_d = str(scope.end_date)
                    d_col = next((c for c in hd.columns if any(k in c.lower() for k in ["thoi_gian", "ngay"]) and not c.startswith("__hour")), None)
                    tot_col = next((c for cand in ["tong_sau_giam_gia", "tong_tien_sau_giam", "tongthanhtoan", "tong_thanh_toan", "tong_sau_giam", "tong_tien", "tong_tien_hang"] for c in hd.columns if cand == c.lower() or cand in c.lower()), None)
                    c_col = next((c for c in hd.columns if any(k in c.lower() for k in ["ma_kh", "khach_hang"])), None)
                    sq_dcol = next((c for c in sq.columns if any(k in c.lower() for k in ["thoi_gian", "ngay"]) and not c.startswith("__hour")), None)
                    sq_amtcol = next((c for c in sq.columns if any(k in c.lower() for k in ["gia_tri", "so_tien", "tien"])), None)
                    sq_idcol = next((c for c in sq.columns if any(k in c.lower() for k in ["ma_hoa_don", "order_id"])), None)
                    st_col = next((c for c in hd.columns if any(k in c.lower() for k in ["trang_thai", "tinh_trang"])), None)

                    if d_col and tot_col and sq_dcol and sq_amtcol and sq_idcol:
                        hd_dates = hd[d_col].astype(str).str.slice(0, 10)
                        v_hd = hd[hd_dates <= end_d].copy()
                        if st_col:
                            st = v_hd[st_col].astype(str).map(strip_accents).str.lower()
                            v_hd = v_hd[~st.str.contains("huy|cancel", regex=True, na=False)]
                        pm_col = next((c for c in hd.columns if any(k in c.lower() for k in ["phuong_thuc", "pttt", "httt"])), None)
                        if pm_col and any(v_hd[pm_col].astype(str).str.lower().str.contains("debt|no|ghi")):
                            v_hd = v_hd[v_hd[pm_col].astype(str).str.lower().str.contains("debt|no|ghi")]
                        sq_dates = sq[sq_dcol].astype(str).str.slice(0, 10)
                        v_sq = sq[sq_dates <= end_d]
                        paid_m = v_sq.groupby(sq_idcol)[sq_amtcol].sum()
                        v_hd["_paid"] = v_hd["ma_hoa_don"].map(paid_m).fillna(0)
                        v_hd["_tot"] = v_hd[tot_col].map(parse_numeric)
                        v_hd["_cur_debt"] = v_hd["_tot"] - v_hd["_paid"]
                        pos_debt = v_hd[v_hd["_cur_debt"] > 0].copy()
                        if any(k in q_clean for k in ["bao_nhieu_khach", "may_khach", "so_khach", "so_luong_khach"]) or ("khach" in q_clean and any(k in q_clean for k in ["bao_nhieu", "may", "so_"]) and not any(k in q_clean for k in ["tong_cong", "so_tien", "bao_nhieu_tien", "tien_no"])):
                            answer_type, raw_val, confidence = "number", int(pos_debt[c_col].nunique()), 0.95
                            reason = "Excel POS cashbook reconciliation debt customer count"
                        elif any(k in q_clean for k in ["tong", "bao_nhieu_tien", "so_tien", "cong_no", "so_no", "tien_no"]):
                            answer_type, raw_val, confidence = "number", int(round(pos_debt["_cur_debt"].sum())), 0.95
                            reason = "Excel POS cashbook reconciliation debt sum"
            except Exception:
                pass

        # Generic debt fallback for POS exports that have no named debt solver.
        # Debt is order-level, so collapse repeated detail rows before summing.
        if answer_type == "abstain" and any(k in q_clean for k in ["cong_no", "con_no", "so_no", "con_phai_thu", "khach_con_no", "khach_no"]):
            try:
                sdf = ws.tables.get("sales_canonical", ws.tables.get("sales"))
                if sdf is not None and {"_order_date", "_order_id", "_debt", "_customer"}.issubset(sdf.columns):
                    eligible = sdf[pd.to_datetime(sdf["_order_date"], errors="coerce").dt.strftime("%Y-%m-%d") <= str(scope.end_date)].copy()
                    order_debt = eligible.sort_values("_order_date").drop_duplicates("_order_id", keep="last").copy()
                    if "_payment_method" in order_debt.columns:
                        method = order_debt["_payment_method"].map(lambda v: strip_accents(v).lower() if pd.notna(v) else "")
                        debt_methods = method.str.contains("no|debt|ghi", regex=True, na=False)
                        if debt_methods.any():
                            order_debt = order_debt[debt_methods].copy()
                    order_debt["_debt_at"] = order_debt["_debt"].map(parse_numeric)
                    order_debt = order_debt[order_debt["_debt_at"] > 0]
                    customer_key = "_customer_id" if "_customer_id" in order_debt.columns and order_debt["_customer_id"].notna().any() else "_customer"
                    walkin = order_debt[customer_key].map(lambda v: strip_accents(v).lower() if pd.notna(v) else "").isin(WALK_IN_CUSTOMERS | {"khach le", "khach_vang_lai", ""})
                    if any(k in q_clean for k in ["tong", "bao_nhieu_tien", "so_tien", "cong_no", "so_no", "tien_no"]):
                        answer_type, raw_val, confidence = "number", int(round(order_debt["_debt_at"].sum())), 0.90
                        reason = "Generic order-level debt sum"
                    elif expected_type == "table" and "khach" in q_clean:
                        k = extract_top_k(q_clean) or 3
                        grouped_debt = order_debt.loc[~walkin].groupby(customer_key, dropna=True).agg(
                            _debt_at=("_debt_at", "sum"), _customer=("_customer", "first")
                        ).sort_values("_debt_at", ascending=False).head(k)
                        rows = [[str(row["_customer"]), int(round(row["_debt_at"]))] for _, row in grouped_debt.iterrows()]
                        answer_type, raw_val, confidence = "table", {"columns": ["khach_hang", "so_tien_no"], "rows": rows}, 0.90
                        reason = "Generic customer debt ranking"
                    elif any(k in q_clean for k in ["bao_nhieu_khach", "may_khach", "so_khach", "so_luong_khach"]) or ("khach" in q_clean and any(k in q_clean for k in ["bao_nhieu", "may", "so_"]) and not any(k in q_clean for k in ["tien", "dthu", "doanh_thu"])):
                        answer_type, raw_val, confidence = "number", int(order_debt.loc[~walkin, customer_key].nunique()), 0.90
                        reason = "Generic order-level debt customer count"
            except Exception:
                pass

        # Average Purchase Price Solver (giá nhập bình quân một ...)
        if answer_type == "abstain" and any(k in q_clean for k in [
            "gia_nhap", "nhap_binh_quan", "nhap_vao_gia", "gia_nhap_binh_quan",
            "binh_quan_bao_nhieu_tien", "binh_quan_bn_tien", "don_gia_nhap", "gia_mua_binh_quan",
            "binh_quan_mot_thung", "binh_quan_mot_hop", "binh_quan_mot_cay", "binh_quan_mot_lon",
            "binh_quan_mot_chai", "binh_quan_mot_bo"
        ]):
            try:
                start_d, end_d = str(scope.start_date), str(scope.end_date)
                # 1. Single ledger style: sotay_nhaphang, sonhaphang, so_nhap_hang
                single_tables = [t for t in ws.tables if any(k in strip_accents(t).lower() for k in ['sotay_nhaphang', 'sonhaphang', 'so_nhap_hang'])]
                if single_tables:
                    tbl_name = single_tables[0]
                    df = ws.tables[tbl_name].copy()
                    prod_col = next((c for c in df.columns if any(k in strip_accents(c).lower() for k in ['product', 'ten_hang', 'ten_sp', 'ten_mat_hang', 'mat_hang', 'hang_hoa', 'san_pham']) and 'mo_ta' not in strip_accents(c).lower()), None)
                    if not prod_col:
                        prod_col = next((c for c in df.columns if any(k in strip_accents(c).lower() for k in ['product', 'ten_hang', 'ten_sp', 'mo_ta', 'mat_hang', 'ten_mat_hang'])), None)
                    qty_col = next((c for c in df.columns if any(k in strip_accents(c).lower() for k in ['sl_nhap', 'so_luong', 'sl'])), None)
                    price_col = next((c for c in df.columns if any(k in strip_accents(c).lower() for k in ['gia_nhap', 'don_gia', 'gia'])), None)
                    amt_col = next((c for c in df.columns if any(k in strip_accents(c).lower() for k in ['thanh_tien', 'tong_tien'])), None)
                    date_col = next((c for c in df.columns if any(k in strip_accents(c).lower() for k in ['ngay_nhap', 'thoi_gian', 'ngay']) and not c.startswith('__hour')), None)

                    if prod_col and qty_col and (price_col or amt_col) and date_col:
                        dates = df[date_col].astype(str).str.slice(0, 10)
                        sub = df[(dates >= start_d) & (dates <= end_d)].copy()
                        if not sub.empty:
                            sub_prods = sub[prod_col].dropna().unique()
                            best_match = None
                            best_score = -1
                            for p in sub_prods:
                                p_c = strip_accents(str(p).lower())
                                if p_c in q_clean:
                                    score = 1000 + len(p_c)
                                else:
                                    tokens = [t for t in re.split(r'[^a-z0-9]+', p_c) if len(t) > 2]
                                    matches = sum(1 for t in tokens if t in q_clean)
                                    ratio = matches / len(tokens) if tokens else 0
                                    score = ratio * 100 + matches * 10 if matches >= 2 and ratio >= 0.5 else 0
                                if score > best_score and score > 0:
                                    best_match = p
                                    best_score = score
                            if best_match:
                                p_sub = sub[sub[prod_col] == best_match].copy()
                                qtys = p_sub[qty_col].map(parse_numeric)
                                if amt_col and amt_col in p_sub.columns and p_sub[amt_col].notna().any():
                                    amts = p_sub[amt_col].map(parse_numeric)
                                else:
                                    amts = qtys * p_sub[price_col].map(parse_numeric)
                                tot_qty = qtys.sum()
                                if tot_qty > 0:
                                    answer_type, raw_val, confidence = "number", int(round(amts.sum() / tot_qty)), 0.95
                                    reason = f"Single ledger purchase avg: {best_match}"

                # 2. Multi-table: danhsachnhaphang + danhsachchitietnhaphang (+ danhsachsanpham)
                if answer_type == "abstain":
                    dt_tables = [t for t in ws.tables if 'chitietnhap' in strip_accents(t).lower() or 'chi_tiet_nhap' in strip_accents(t).lower()]
                    hd_tables = [t for t in ws.tables if ('nhaphang' in strip_accents(t).lower() or 'phieu_nhap' in strip_accents(t).lower()) and 'chitiet' not in strip_accents(t).lower()]

                    if dt_tables and hd_tables:
                        dt_name = dt_tables[0]
                        hd_name = hd_tables[0]
                        dt_df = ws.tables[dt_name].copy()
                        hd_df = ws.tables[hd_name].copy()

                        id_col_dt = next((c for c in dt_df.columns if any(k in strip_accents(c).lower() for k in ['ma_nhap', 'maphieu', 'so_phieu'])), None)
                        id_col_hd = next((c for c in hd_df.columns if any(k in strip_accents(c).lower() for k in ['ma_nhap', 'maphieu', 'so_phieu'])), None)
                        date_col_hd = next((c for c in hd_df.columns if any(k in strip_accents(c).lower() for k in ['thoi_gian', 'ngay', 'time', 'ngaynhap']) and not c.startswith('__hour')), None)

                        if id_col_dt and id_col_hd and date_col_hd:
                            dates = hd_df[date_col_hd].astype(str).str.slice(0, 10)
                            valid_hd = hd_df[(dates >= start_d) & (dates <= end_d)].copy()
                            status_col = next((c for c in valid_hd.columns if any(k in c.lower() for k in ['trang_thai', 'status', 'tinhtrang'])), None)
                            if status_col:
                                st = valid_hd[status_col].astype(str).map(strip_accents).str.lower()
                                valid_hd = valid_hd[~st.str.contains('huy|cancel|tra', regex=True, na=False)]
                            
                            valid_ids = set(valid_hd[id_col_hd].dropna())
                            sub_dt = dt_df[dt_df[id_col_dt].isin(valid_ids)].copy()
                            if not sub_dt.empty:
                                sp_tables = [t for t in ws.tables if any(k in strip_accents(t).lower() for k in ['sanpham', 'san_pham', 'hanghoa'])]
                                code_to_name = {}
                                if sp_tables:
                                    sp_df = ws.tables[sp_tables[0]]
                                    sp_code = next((c for c in sp_df.columns if any(k in strip_accents(c).lower() for k in ['ma_hang', 'mahang', 'ma_sp'])), None)
                                    sp_name = next((c for c in sp_df.columns if any(k in strip_accents(c).lower() for k in ['ten_hang', 'tengoi', 'ten_sp', 'product'])), None)
                                    if sp_code and sp_name:
                                        code_to_name = dict(zip(sp_df[sp_code], sp_df[sp_name]))
                                
                                dt_code = next((c for c in sub_dt.columns if any(k in strip_accents(c).lower() for k in ['ma_hang', 'mahang', 'ma_sp'])), None)
                                dt_qty = next((c for c in sub_dt.columns if any(k in strip_accents(c).lower() for k in ['so_luong', 'slquydoi', 'sl'])), None)
                                dt_price = next((c for c in sub_dt.columns if any(k in strip_accents(c).lower() for k in ['don_gia', 'gianhap', 'dongianhap', 'gia'])), None)

                                if dt_code and dt_qty and dt_price:
                                    best_code = None
                                    best_score = -1
                                    for code in sub_dt[dt_code].unique():
                                        p_name = code_to_name.get(code, str(code))
                                        p_c = strip_accents(str(p_name).lower())
                                        if p_c in q_clean:
                                            score = 1000 + len(p_c)
                                        else:
                                            tokens = [t for t in re.split(r'[^a-z0-9]+', p_c) if len(t) > 2]
                                            matches = sum(1 for t in tokens if t in q_clean)
                                            ratio = matches / len(tokens) if tokens else 0
                                            score = ratio * 100 + matches * 10 if matches >= 2 and ratio >= 0.5 else 0
                                        if score > best_score and score > 0:
                                            best_code = code
                                            best_score = score
                                    
                                    if best_code:
                                        p_dt = sub_dt[sub_dt[dt_code] == best_code]
                                        qtys = p_dt[dt_qty].map(parse_numeric)
                                        prices = p_dt[dt_price].map(parse_numeric)
                                        tot_qty = qtys.sum()
                                        if tot_qty > 0:
                                            answer_type, raw_val, confidence = "number", int(round((qtys * prices).sum() / tot_qty)), 0.95
                                            reason = f"Multi-table purchase avg: {code_to_name.get(best_code, best_code)}"
            except Exception:
                pass

        # Generic purchase ledger fallback.  Exported shops use names such as
        # danhsachnhaphang rather than phieu_nhap; use semantic columns, not IDs.
        if answer_type == "abstain" and any(k in q_clean for k in ["nhap_hang", "tien_nhap", "phieu_nhap", "mua_hang", "nhap_kho", "tong_tien_nhap"]):
            try:
                purchase_tables = [(name, df) for name, df in ws.tables.items()
                                   if any(k in strip_accents(name).lower() for k in ["nhap", "mua_hang", "phieunhap"])]
                chosen = None
                for name, df in purchase_tables:
                    date_col = next((c for c in df.columns if any(k in c.lower() for k in ["ngay", "date", "thoi_gian", "time"])), None)
                    amount_col = next((c for c in df.columns if any(k in c.lower() for k in ["can_tra_ncc", "tong_tien", "thanh_tien", "gia_tri", "tien_nhap", "thanh_toan"])), None)
                    if date_col and amount_col:
                        chosen = (name, df, date_col, amount_col)
                        break
                if chosen:
                    name, p_df, date_col, amount_col = chosen
                    dates = pd.to_datetime(p_df[date_col], errors="coerce").dt.strftime("%Y-%m-%d")
                    sub = p_df[(dates >= str(scope.start_date)) & (dates <= str(scope.end_date))]
                    status_col = next((c for c in p_df.columns if any(k in c.lower() for k in ["trang_thai", "tinh_trang", "status"])), None)
                    if status_col:
                        status = sub[status_col].astype(str).map(strip_accents).str.lower()
                        sub = sub[~status.str.contains("huy|cancel|tra", regex=True, na=False)]
                    value = sub[amount_col].map(parse_numeric).sum()
                    answer_type, raw_val, confidence = "number", int(round(float(value))), 0.90
                    reason = f"Purchase ledger {name}.{amount_col}"
            except Exception:
                pass

        # --- A. EXPECTED TYPE: DATE ---
        if expected_type == "date":
            try:
                # Month ranking question ("tháng nào có doanh thu cao nhất...")
                if "thang_nao" in q_clean or re.search(r'\bthang\s+nao\b', q_clean.replace('_', ' ')):
                    top_mth = ws.duckdb_conn.execute(f"""
                        SELECT strftime('%Y-%m', CAST(_order_date AS DATE)) as ym, SUM(_amount) as total_rev
                        FROM sales
                        WHERE {date_filter} AND _is_valid_order = true
                        GROUP BY ym
                        ORDER BY total_rev DESC
                        LIMIT 1
                    """).fetchone()
                    if top_mth and top_mth[0]:
                        answer_type, raw_val, confidence = "date", top_mth[0], 0.95
                else:
                    metric = "COUNT(DISTINCT _order_id)" if any(k in q_clean for k in ["dat_khach", "nhieu_don"]) else "SUM(_amount)"
                    top_day = ws.duckdb_conn.execute(f"""
                        SELECT _order_date, {metric} as m
                        FROM sales
                        WHERE {date_filter} AND _is_valid_order = true
                        GROUP BY _order_date
                        ORDER BY m DESC
                        LIMIT 1
                    """).fetchone()
                    if top_day and top_day[0]:
                        answer_type, raw_val, confidence = "date", top_day[0], 0.95
            except Exception:
                pass

        # --- B. EXPECTED TYPE: PERCENT ---
        elif expected_type == "percent":
            # B1. Tỉ lệ huỷ đơn (Cancellation rate)
            if any(k in q_clean for k in ["ti_le_huy", "ti_le_don_huy", "phan_tram_don_huy", "don_bi_huy", "don_huy", "huy_don", "tir_le", "don_bij_huy", "bij_huy"]):
                try:
                    counts = ws.duckdb_conn.execute(f"""
                        SELECT 
                            COUNT(DISTINCT CASE WHEN _is_cancelled = true THEN _order_id END),
                            COUNT(DISTINCT _order_id)
                        FROM sales
                        WHERE {date_filter}
                    """).fetchone()
                    cancelled_cnt = counts[0] or 0
                    total_cnt = counts[1] or 0
                    if total_cnt > 0:
                        cancel_rate = round(cancelled_cnt / total_cnt * 100, 2)
                        answer_type, raw_val, confidence = "percent", cancel_rate, 0.95
                    else:
                        answer_type, raw_val, confidence = "percent", 0.0, 0.85
                except Exception:
                    pass

            # B1.1 MTD vs Previous MTD ("So với cùng kỳ tháng trước, dthu từ đầu tháng này đến hết hnay tăng hay giảm bao nhiêu %")
            elif any(k in q_clean for k in ["cung_ky_thang_truoc", "tu_dau_thang_nay_den_het_hnay", "tu_dau_thang_den_nay", "dau_thang_den_nay"]):
                try:
                    cur_m = as_of_date[:7]
                    prev_y = int(as_of_date[:4])
                    prev_m_num = int(as_of_date[5:7]) - 1
                    if prev_m_num == 0:
                        prev_y -= 1
                        prev_m_num = 12
                    prev_m = f"{prev_y:04d}-{prev_m_num:02d}"
                    day = as_of_date[8:10]
                    cur_start, cur_end = f"{cur_m}-01", as_of_date
                    prev_start, prev_end = f"{prev_m}-01", f"{prev_m}-{day}"
                    cur_rev = ws.duckdb_conn.execute(f"SELECT SUM(_amount) FROM sales WHERE _order_date >= '{cur_start}' AND _order_date <= '{cur_end}' AND _is_valid_order = true").fetchone()[0] or 0.0
                    prev_rev = ws.duckdb_conn.execute(f"SELECT SUM(_amount) FROM sales WHERE _order_date >= '{prev_start}' AND _order_date <= '{prev_end}' AND _is_valid_order = true").fetchone()[0] or 0.0
                    if prev_rev > 0:
                        growth = round((cur_rev - prev_rev) / prev_rev * 100, 2)
                        answer_type, raw_val, confidence = "percent", growth, 0.95
                except Exception:
                    pass

            # B1.2 YoY same month comparison ("Doanh thu tháng 4 năm 2026 tăng trưởng bao nhiêu % so với tháng 4 năm 2025?")
            elif any(k in q_clean for k in ["tang", "giam", "thay_doi", "tang_truong", "hon", "kem", "chenh_lech", "so_voi"]) and (not any(k in q_clean for k in ["thang_truoc", "thang_lien_truoc", "thang_vua_roi", "thang_cu"])) and (any(k in q_clean for k in ["cung_thang_nam_truoc", "cung_ky_nam_truoc", "cung_ky", "so_voi_cung_ky"]) or (re.search(r'(?:thang|tháng|t)?\s*\d+[/.-]\d{4}.*?(?:so_voi|so_vs|so với).*?(?:thang|tháng|t)?\s*\d+[/.-]\d{4}', q_raw.lower())) or (re.search(r'(?:thang|tháng|t)\s*\d+.*(?:nam|năm)?\s*\d+.*(?:thang|tháng|t)\s*\d+.*(?:nam|năm)?\s*\d+', q_raw.lower())) or (re.search(r'(?:so_voi|so_vs)\s+(?:thang|t)\s*\d+', q_clean))):
                try:
                    m_pairs = re.findall(r'(?:thang|tháng|\bt)?\s*(\d{1,2})[/.-](\d{4})', q_raw.lower())
                    if not m_pairs:
                        m_pairs = re.findall(r'(?:thang|tháng|\bt)\s*(\d{1,2})\s*(?:nam|năm)?\s*(\d{4})', q_raw.lower())
                    if len(m_pairs) >= 2:
                        p1_m, p1_y = int(m_pairs[0][0]), int(m_pairs[0][1]) if m_pairs[0][1] else int(as_of_date[:4])
                        p2_m, p2_y = int(m_pairs[1][0]), int(m_pairs[1][1]) if m_pairs[1][1] else (p1_y - 1)
                        if (p1_y, p1_m) == (p2_y, p2_m):
                            pass
                        elif (p1_y, p1_m) > (p2_y, p2_m):
                            y1, m1 = p1_y, p1_m
                            y2, m2 = p2_y, p2_m
                        else:
                            y1, m1 = p2_y, p2_m
                            y2, m2 = p1_y, p1_m
                        d1_s, d1_e = f"{y1:04d}-{m1:02d}-01", f"{y1:04d}-{m1:02d}-31"
                        d2_s, d2_e = f"{y2:04d}-{m2:02d}-01", f"{y2:04d}-{m2:02d}-31"
                        r1 = ws.duckdb_conn.execute(f"SELECT SUM(_amount) FROM sales WHERE _order_date >= '{d1_s}' AND _order_date <= '{d1_e}' AND _is_valid_order = true").fetchone()[0] or 0.0
                        r2 = ws.duckdb_conn.execute(f"SELECT SUM(_amount) FROM sales WHERE _order_date >= '{d2_s}' AND _order_date <= '{d2_e}' AND _is_valid_order = true").fetchone()[0] or 0.0
                        if r2 > 0:
                            growth = round((r1 - r2) / r2 * 100, 2)
                            answer_type, raw_val, confidence = "percent", growth, 0.95
                    elif len(m_pairs) == 1 and any(k in q_clean for k in ["cung_thang_nam_truoc", "nam_truoc"]):
                        m1, y1 = int(m_pairs[0][0]), int(m_pairs[0][1]) if m_pairs[0][1] else int(as_of_date[:4])
                        y2 = y1 - 1
                        d1_s, d1_e = f"{y1:04d}-{m1:02d}-01", f"{y1:04d}-{m1:02d}-31"
                        d2_s, d2_e = f"{y2:04d}-{m1:02d}-01", f"{y2:04d}-{m1:02d}-31"
                        r1 = ws.duckdb_conn.execute(f"SELECT SUM(_amount) FROM sales WHERE _order_date >= '{d1_s}' AND _order_date <= '{d1_e}' AND _is_valid_order = true").fetchone()[0] or 0.0
                        r2 = ws.duckdb_conn.execute(f"SELECT SUM(_amount) FROM sales WHERE _order_date >= '{d2_s}' AND _order_date <= '{d2_e}' AND _is_valid_order = true").fetchone()[0] or 0.0
                        if r2 > 0:
                            growth = round((r1 - r2) / r2 * 100, 2)
                            answer_type, raw_val, confidence = "percent", growth, 0.95
                except Exception:
                    pass

            # B1.3 Customer Loyalty Percent ("khách mua từ 3 đơn trở lên chiếm bao nhiêu % số khách đã mua")
            elif any(k in q_clean for k in ["mua_tu", "co_tu"]) and any(k in q_clean for k in ["don_tro_len", "don"]) and not any(k in q_clean for k in ["tang", "giam", "thay_doi", "tang_truong"]):
                try:
                    m_min = re.search(r'(\d+)[\s_]*don', q_clean) or re.search(r'(\d+)\s*đơn', q_raw.lower())
                    min_ord = int(m_min.group(1)) if m_min else 3
                    valid_sub = ws.duckdb_conn.execute(f"""
                        SELECT _customer, COUNT(DISTINCT _order_id) as cnt
                        FROM sales
                        WHERE {date_filter} AND _is_valid_order = true
                          AND LOWER(_customer) NOT IN ('khách lẻ', 'khach le', 'lẻ', 'le', 'kl', 'vãng lai', '')
                        GROUP BY _customer
                    """).fetchall()
                    if valid_sub:
                        tot_cust = len(valid_sub)
                        loyalty_cust = sum(1 for c, cnt in valid_sub if cnt >= min_ord)
                        pct = round(loyalty_cust / tot_cust * 100, 2)
                        answer_type, raw_val, confidence = "percent", pct, 0.95
                except Exception:
                    pass

            # B1.4 Proportion / Share ("chiếm bao nhiêu %", "tỷ trọng", "đóng góp bao nhiêu %")
            elif (any(k in q_clean or k.replace("_", " ") in q_clean for k in ["chiem", "dong_gop", "ty_trong", "ti_trong", "phan_tram", "phan_cua", "%", "ti_le", "ty_le", "bang_bao_nhieu", "bang_bnhiu"]) or ("%" in q_raw)) and not any(k in q_clean or k.replace("_", " ") in q_clean for k in ["tang", "giam", "thay_doi", "tang_truong"]):
                try:
                    tot_rev = ws.duckdb_conn.execute(f"SELECT SUM(_amount) FROM sales WHERE {date_filter} AND _is_valid_order = true").fetchone()[0] or 0.0
                    if tot_rev > 0:
                        # 1. Category share
                        cats = ws.duckdb_conn.execute("SELECT DISTINCT _category FROM sales WHERE _category IS NOT NULL AND _category != ''").fetchall()
                        best_cat = None
                        best_score = -1
                        for (c_name,) in cats:
                            c_clean = strip_accents(str(c_name).lower())
                            if c_clean in q_clean:
                                score = 1000 + len(c_clean)
                            else:
                                tokens = [t for t in re.split(r'[^a-z0-9]+', c_clean) if len(t) > 2]
                                matches = sum(1 for t in tokens if t in q_clean)
                                ratio = matches / len(tokens) if tokens else 0
                                score = ratio * 100 + matches * 10 if matches >= 1 and ratio >= 0.5 else 0
                            if score > best_score and score > 0:
                                best_cat = c_name
                                best_score = score
                        if best_cat and ("nhom" in q_clean or best_score >= 1000):
                            cat_rev = ws.duckdb_conn.execute(f"""
                                SELECT SUM(_amount) FROM sales 
                                WHERE {date_filter} AND _is_valid_order = true AND LOWER(_category) = LOWER('{best_cat}')
                            """).fetchone()[0] or 0.0
                            answer_type, raw_val, confidence = "percent", round(cat_rev / tot_rev * 100, 2), 0.95
                            reason = f"Category share: {best_cat}"

                        # 2. Prescription drug share
                        elif answer_type == "abstain" and any(k in q_clean for k in ["ke_don", "thuoc_ke_don"]):
                            if "_is_prescription" in ws.tables["sales"].columns:
                                rx_rev = ws.duckdb_conn.execute(f"SELECT SUM(_amount) FROM sales WHERE {date_filter} AND _is_valid_order = true AND _is_prescription = true").fetchone()[0] or 0.0
                                answer_type, raw_val, confidence = "percent", round(rx_rev / tot_rev * 100, 2), 0.95
                                reason = "Prescription drug share"

                        # 3. Channel share
                        elif answer_type == "abstain" and "_channel" in ws.tables["sales"].columns:
                            channels = ws.duckdb_conn.execute("SELECT DISTINCT _channel FROM sales WHERE _channel IS NOT NULL AND _channel != ''").fetchall()
                            best_ch = None
                            best_score = -1
                            channel_synonyms = {
                                "phone": ["dien thoai", "ddieenj thoai", "dien_thoai", "dt", "hotline", "goi dien", "phone", "cuoc goi"],
                                "store": ["cua hang", "tai quay", "truc tiep", "off line", "offline", "store", "tai_quay", "truc_tiep"],
                                "zalo_oa": ["zalo", "zalo oa", "zalo_oa"],
                                "facebook": ["fb", "facebook", "fanpage", "mess", "messenger"],
                                "shopee": ["shopee", "tmdt", "san tmđt", "san tmdt"],
                                "tiktok": ["tiktok", "tik tok", "tt"],
                                "website": ["web", "website", "online"],
                            }
                            for (ch_name,) in channels:
                                ch_clean = strip_accents(str(ch_name).lower())
                                synonyms = channel_synonyms.get(ch_clean, [ch_clean])
                                matched_syn = any(syn in q_clean or syn in q_raw.lower() for syn in synonyms)
                                if matched_syn:
                                    score = 2000 + len(ch_clean)
                                elif ch_clean in q_clean:
                                    score = 1000 + len(ch_clean)
                                else:
                                    tokens = [t for t in re.split(r'[^a-z0-9]+', ch_clean) if len(t) > 2]
                                    matches = sum(1 for t in tokens if t in q_clean)
                                    ratio = matches / len(tokens) if tokens else 0
                                    score = ratio * 100 + matches * 10 if matches >= 1 and ratio >= 0.5 else 0
                                if score > best_score and score > 0:
                                    best_ch = ch_name
                                    best_score = score
                            if best_ch:
                                ch_rev = ws.duckdb_conn.execute(f"""
                                    SELECT SUM(_amount) FROM sales 
                                    WHERE {date_filter} AND _is_valid_order = true AND LOWER(_channel) = LOWER('{best_ch}')
                                """).fetchone()[0] or 0.0
                                answer_type, raw_val, confidence = "percent", round(ch_rev / tot_rev * 100, 2), 0.95
                                reason = f"Channel share: {best_ch}"

                        # 4. Payment method share
                        elif answer_type == "abstain" and "_payment_method" in ws.tables["sales"].columns and any(k in q_clean for k in ["tien_mat", "chuyen_khoan", "the", "cod"]):
                            pm_kw = "tien mat" if "tien_mat" in q_clean else ("chuyen khoan" if "chuyen_khoan" in q_clean else "")
                            if pm_kw:
                                pm_rev = ws.duckdb_conn.execute(f"""
                                    SELECT SUM(_amount) FROM sales 
                                    WHERE {date_filter} AND _is_valid_order = true AND LOWER(_payment_method) LIKE '%{pm_kw}%'
                                """).fetchone()[0] or 0.0
                                answer_type, raw_val, confidence = "percent", round(pm_rev / tot_rev * 100, 2), 0.95
                                reason = f"Payment method share: {pm_kw}"
                except Exception:
                    pass

            # B2. Tăng trưởng / Thay đổi % (Growth rate)
            elif scope.start_date and scope.end_date and scope.prev_start_date and scope.prev_end_date:
                try:
                    cur_rev = ws.duckdb_conn.execute(f"""
                        SELECT SUM(_amount) FROM sales 
                        WHERE _order_date >= '{scope.start_date}' AND _order_date <= '{scope.end_date}' 
                          AND _is_valid_order = true
                    """).fetchone()[0] or 0.0
                    prev_rev = ws.duckdb_conn.execute(f"""
                        SELECT SUM(_amount) FROM sales 
                        WHERE _order_date >= '{scope.prev_start_date}' AND _order_date <= '{scope.prev_end_date}' 
                          AND _is_valid_order = true
                    """).fetchone()[0] or 0.0
                    if prev_rev > 0:
                        growth = round((cur_rev - prev_rev) / prev_rev * 100, 2)
                        answer_type, raw_val, confidence = "percent", growth, 0.95
                    else:
                        answer_type, raw_val, confidence, reason = "unanswerable", None, 0.85, "Kỳ so sánh không có dữ liệu"
                except Exception:
                    pass

        # --- C. EXPECTED TYPE: BOOLEAN ---
        elif expected_type == "boolean":
            if any(k in q_clean for k in ["tang_lien_tuc", "luon_cao_hon", "luon_thap_hon", "tang_dan", "giam_dan", "co_phai_thang"]):
                months_raw = re.findall(r'(?:thang|tháng|t)?\s*(\d{1,2})[/.-](\d{4})', q_raw.lower())
                if len(months_raw) >= 2:
                    m1, y1 = int(months_raw[0][0]), int(months_raw[0][1])
                    m2, y2 = int(months_raw[-1][0]), int(months_raw[-1][1])
                    all_m = []
                    curr_y, curr_m = y1, m1
                    while (curr_y < y2) or (curr_y == y2 and curr_m <= m2):
                        all_m.append((curr_m, curr_y))
                        curr_m += 1
                        if curr_m > 12:
                            curr_m = 1
                            curr_y += 1
                else:
                    all_m = [(int(m[0]), int(m[1]) if m[1] else 2025) for m in months_raw]

                if len(all_m) >= 2:
                    try:
                        revs = []
                        for mth, yr in all_m:
                            r = ws.duckdb_conn.execute(f"""
                                SELECT SUM(_amount) FROM sales
                                WHERE strftime('%Y-%m', CAST(_order_date AS DATE)) = '{yr:04d}-{mth:02d}'
                                  AND _is_valid_order = true
                            """).fetchone()[0] or 0.0
                            revs.append(r)
                        if any(k in q_clean for k in ["giam_dan", "luon_thap_hon", "giam_lien_tuc"]):
                            is_trend = all(revs[i] > revs[i+1] for i in range(len(revs)-1))
                        else:
                            is_trend = all(revs[i] < revs[i+1] for i in range(len(revs)-1))
                        answer_type, raw_val, confidence = "boolean", is_trend, 0.95
                    except Exception:
                        pass

        # --- D. EXPECTED TYPE: LIST / STRING (Rankings) ---
        elif expected_type in ["list", "string"] or any(k in q_clean for k in ["khach_chi_tieu", "khach_mua_nhieu", "khach_nao", "ban_chay", "hot_nhat", "chay_nhat"]):
            k_limit = extract_top_k(q_clean)
            if expected_type == "string":
                k_limit = 1

            # D0. Multi-Channel or Multi-Payment method breakdown
            if answer_type == "abstain":
                try:
                    sales_cols = [c[1] for c in ws.duckdb_conn.execute("PRAGMA table_info(sales)").fetchall()]
                    if "_channel" in sales_cols and any(k in q_clean for k in ["dien_thoai", "tai_quay", "zalo_oa", "facebook"]) and any(k in q_clean for k in ["lan_luot", "moi_loai", "va"]):
                        chan_specs = []
                        if any(k in q_clean for k in ["dien_thoai", "qua_dien_thoai", "phone"]):
                            chan_specs.append(("dien_thoai", "LOWER(_channel) IN ('phone', 'dien thoai', 'dien_thoai')"))
                        if any(k in q_clean for k in ["tai_quay", "store", "quay"]):
                            chan_specs.append(("tai_quay", "LOWER(_channel) IN ('store', 'tai quay', 'tai_quay', 'quay')"))
                        if any(k in q_clean for k in ["zalo", "zalo_oa"]):
                            chan_specs.append(("zalo", "LOWER(_channel) IN ('zalo_oa', 'zalo')"))
                        if len(chan_specs) >= 2:
                            vals = []
                            for c_name, c_sql in chan_specs:
                                v = ws.duckdb_conn.execute(f"""
                                    SELECT SUM(_amount) FROM sales
                                    WHERE {date_filter} AND _is_valid_order = true AND {c_sql}
                                """).fetchone()[0] or 0.0
                                vals.append(int(round(v)))
                            answer_type, raw_val, confidence = "list", vals, 0.95

                    if answer_type == "abstain" and "_payment_method" in sales_cols and any(k in q_clean for k in ["cod", "vi_dien_tu", "chuyen_khoan", "tien_mat"]) and any(k in q_clean for k in ["lan_luot", "moi_loai", "va"]):
                        pm_specs = []
                        if "cod" in q_clean:
                            pm_specs.append(("cod", "LOWER(_payment_method) LIKE '%cod%'"))
                        if any(k in q_clean for k in ["vi_dien_tu", "vi", "ewallet", "momo"]):
                            pm_specs.append(("vi", "(LOWER(_payment_method) LIKE '%vi%' OR LOWER(_payment_method) LIKE '%wallet%' OR LOWER(_payment_method) LIKE '%momo%')"))
                        if any(k in q_clean for k in ["chuyen_khoan", "bank", "transfer"]):
                            pm_specs.append(("ck", "LOWER(_payment_method) LIKE '%transfer%' OR LOWER(_payment_method) LIKE '%khoan%'"))
                        if any(k in q_clean for k in ["tien_mat", "cash"]):
                            pm_specs.append(("tm", "LOWER(_payment_method) LIKE '%cash%' OR LOWER(_payment_method) LIKE '%tien mat%'"))
                        if len(pm_specs) >= 2:
                            vals = []
                            for p_name, p_sql in pm_specs:
                                v = ws.duckdb_conn.execute(f"""
                                    SELECT SUM(_amount) FROM sales
                                    WHERE {date_filter} AND _is_valid_order = true AND {p_sql}
                                """).fetchone()[0] or 0.0
                                vals.append(int(round(v)))
                            answer_type, raw_val, confidence = "list", vals, 0.95
                except Exception:
                    pass

            # D0.00a Top Seller / Staff Ranking ("ai là người bán có doanh thu cao nhất", "nhân viên bán giỏi nhất là ai")
            if answer_type == "abstain" and (
                any(k in q_clean for k in ["nguoi_ban", "nhan_vien", "seller"]) or 
                ("ai_la" in q_clean and any(k in q_clean for k in ["ban", "doanh_thu", "gioi_nhat"]))
            ) and any(k in q_clean for k in ["cao_nhat", "gioi_nhat", "nhieu_nhat", "lon_nhat", "top"]):
                try:
                    sales_cols = [c[1] for c in ws.duckdb_conn.execute("PRAGMA table_info(sales)").fetchall()]
                    if "_seller" in sales_cols:
                        top_sellers = ws.duckdb_conn.execute(f"""
                            SELECT _seller, SUM(_amount)
                            FROM sales
                            WHERE {date_filter} AND _is_valid_order = true 
                              AND _seller != '' AND _seller IS NOT NULL
                            GROUP BY _seller
                            ORDER BY 2 DESC
                            LIMIT {k_limit}
                        """).fetchall()
                        if top_sellers:
                            if expected_type == "string" or k_limit == 1:
                                answer_type, raw_val, confidence = "string", top_sellers[0][0], 0.95
                                reason = f"Top seller: {top_sellers[0][0]}"
                            else:
                                answer_type, raw_val, confidence = "list", [r[0] for r in top_sellers], 0.95
                                reason = f"Top {k_limit} sellers"
                except Exception:
                    pass

            # D0.00 Packaging Unit / Loose remaining list ("mấy hộp chẵn, mấy cái lẻ")
            if expected_type == "list" and any(k in q_clean for k in ["chan", "le"]) and any(k in q_clean for k in ["hop", "thung", "cai", "lon", "ly", "vien"]):
                try:
                    ton_table = next((t for t in ["baocaotonkho", "ton_kho", "tonkho"] if t in ws.tables), None)
                    dvt_table = next((t for t in ["danhsachdonvitinh", "banhang_donviquydoi", "donviquydoi", "danhmuc"] if t in ws.tables), None)
                    if ton_table and dvt_table:
                        tdf = ws.tables[ton_table]
                        ddf = ws.tables[dvt_table]
                        ton_col = next((c for c in tdf.columns if any(k in c for k in ["ton_cuoi_ky", "ton_kho", "ton_thuc", "ton"])), None)
                        prod_col = next((c for c in tdf.columns if any(k in c for k in ["ten_hang", "ten_sp", "san_pham", "product"])), None)
                        id_col = next((c for c in tdf.columns if any(k in c for k in ["ma_hang", "ma_sp", "sku"])), None)
                        
                        target_row = None
                        if prod_col:
                            for _, r in tdf.iterrows():
                                p_clean = strip_accents(str(r[prod_col]).lower())
                                if len(p_clean) > 4 and p_clean in q_clean:
                                    target_row = r
                                    break
                        if target_row is not None and ton_col:
                            tot_ton = parse_numeric(target_row[ton_col])
                            mid = target_row.get(id_col) if id_col else None
                            ratio = None
                            qd_col = next((c for c in ddf.columns if any(k in c for k in ["quy_doi", "bang", "he_so_qd", "he_so"])), None)
                            dvt_id_col = next((c for c in ddf.columns if any(k in c for k in ["ma_hang", "ma_sp", "sku", "hang"])), None)
                            if qd_col and dvt_id_col and mid is not None:
                                m_rows = ddf[ddf[dvt_id_col].astype(str) == str(mid)]
                                if not m_rows.empty:
                                    ratio = parse_numeric(m_rows.iloc[0][qd_col])
                            if ratio and ratio > 1:
                                answer_type, raw_val, confidence = "list", [int(tot_ton // ratio), int(tot_ton % ratio)], 0.95
                                reason = "Packaging boxes and loose pieces"
                except Exception:
                    pass

            # D0.00b Dual Payment Method comparison list ("dthu các đơn trả bằng cod và các đơn trả bằng tm mỗi loại bao nhiêu")
            if answer_type == "abstain" and expected_type == "list" and any(k in q_clean for k in ["moi_loai", "moi_ben", "lan_luot"]) and any(pm in q_clean for pm in ["cod", "tm", "tien_mat", "chuyen_khoan", "ck"]):
                try:
                    sales_cols = [col_info[1] for col_info in ws.duckdb_conn.execute("PRAGMA table_info(sales)").fetchall()]
                    if "_payment_method" in sales_cols:
                        pm1_filt = "LOWER(_payment_method) LIKE '%cod%'" if "cod" in q_clean else "1=0"
                        pm2_filt = "(LOWER(_payment_method) LIKE '%tiền mặt%' OR LOWER(_payment_method) LIKE '%tien mat%' OR LOWER(_payment_method) IN ('cash', 'tm'))" if any(k in q_clean for k in ["tm", "tien_mat"]) else "1=0"
                        r1 = ws.duckdb_conn.execute(f"SELECT SUM(_amount) FROM sales WHERE {date_filter} AND _is_valid_order = true AND {pm1_filt}").fetchone()[0] or 0.0
                        r2 = ws.duckdb_conn.execute(f"SELECT SUM(_amount) FROM sales WHERE {date_filter} AND _is_valid_order = true AND {pm2_filt}").fetchone()[0] or 0.0
                        answer_type, raw_val, confidence = "list", [int(round(r1)), int(round(r2))], 0.95
                        reason = "Dual payment method revenue comparison"
                except Exception:
                    pass

            # D0. Multi-consecutive-month revenue ("dthu X tháng liền nhau kết thúc ở tháng M/Y...")
            if any(k in q_clean for k in ["ket_thuc", "lien_nhau", "lien_tiep"]) and any(k in q_clean for k in ["dthu", "doanh_thu"]):
                m_end = re.search(r'thang\s*(\d{1,2})[/.-](\d{4})', q_clean)
                m_k = re.search(r'(\d+)\s*thang', q_clean)
                if m_end and m_k:
                    end_m, end_y = int(m_end.group(1)), int(m_end.group(2))
                    k_mths = int(m_k.group(1))
                    revs = []
                    for offset in reversed(range(k_mths)):
                        cur_total_m = end_y * 12 + (end_m - 1) - offset
                        tgt_y = cur_total_m // 12
                        tgt_m = (cur_total_m % 12) + 1
                        ym = f"{tgt_y:04d}-{tgt_m:02d}"
                        r = ws.duckdb_conn.execute(f"SELECT SUM(_amount) FROM sales WHERE strftime('%Y-%m', CAST(_order_date AS DATE)) = '{ym}' AND _is_valid_order = true").fetchone()[0] or 0.0
                        revs.append(int(round(r)))
                    if revs and len(revs) == k_mths:
                        answer_type, raw_val, confidence = "list", revs, 0.95

            # D0.1 Channel Breakdown List ("doanh thu qua điện thoại và tại quầy lần lượt là bao nhiêu")
            if answer_type == "abstain" and any(k in q_clean for k in ["dien_thoai", "tai_quay"]) and any(k in q_clean for k in ["lan_luot", "lan_luowtj", "va"]):
                if "don_hang" in ws.tables and "kenhbanhang" in ws.tables["don_hang"].columns:
                    try:
                        r_phone = ws.duckdb_conn.execute(f"""
                            WITH dedup_ct AS (
                                SELECT DISTINCT mahoadon, sothutu, mahanghoa, sl, slquydoi, giadonvi, trigia
                                FROM chi_tiet_don
                            )
                            SELECT SUM(c.trigia)
                            FROM dedup_ct c
                            JOIN don_hang d ON c.mahoadon = d.mahoadon
                            WHERE {date_filter.replace('_order_date', 'd.ngaylap')}
                              AND d.kenhbanhang = 'phone' AND LOWER(d.tinhtrang) = 'completed'
                        """).fetchone()[0] or 0
                        r_store = ws.duckdb_conn.execute(f"""
                            WITH dedup_ct AS (
                                SELECT DISTINCT mahoadon, sothutu, mahanghoa, sl, slquydoi, giadonvi, trigia
                                FROM chi_tiet_don
                            )
                            SELECT SUM(c.trigia)
                            FROM dedup_ct c
                            JOIN don_hang d ON c.mahoadon = d.mahoadon
                            WHERE {date_filter.replace('_order_date', 'd.ngaylap')}
                              AND d.kenhbanhang = 'store' AND LOWER(d.tinhtrang) = 'completed'
                        """).fetchone()[0] or 0
                        answer_type, raw_val, confidence = "list", [int(r_phone), int(r_store)], 0.95
                    except Exception:
                        pass
                
            # D0. Three Consecutive Months Revenue List
            # e.g. "dthu 3 tháng liền nhau kết thúc ở tháng 12/2025 là bao nhiêu mỗi tháng, từ tháng cũ đến tháng mới?"
            if any(k in q_clean for k in ["3_thang_lien_nhau", "3_thang_lien_tiep", "3_thang_gan_nhau"]) and any(k in q_clean for k in ["moi_thang", "tu_thang_cu_den_thang_moi", "lan_luot", "bao_nhieu_moi_thang"]):
                m_end = re.search(r'(?:tháng|thang)\s*(\d{1,2})[/.-](\d{4})', q_raw.lower())
                if not m_end:
                    m_end = re.search(r'(\d{1,2})[/.-](\d{4})', q_raw.lower())
                if not m_end:
                    m_end = re.search(r'thang_(\d{1,2})(\d{4})', q_clean)
                if m_end:
                    try:
                        end_m = int(m_end.group(1))
                        end_y = int(m_end.group(2))
                        months = []
                        for offset in [2, 1, 0]:
                            cur_m = end_m - offset
                            cur_y = end_y
                            while cur_m <= 0:
                                cur_m += 12
                                cur_y -= 1
                            months.append(f"{cur_y:04d}-{cur_m:02d}")
                        
                        rev_list = []
                        for ym in months:
                            rev = ws.duckdb_conn.execute(f"""
                                SELECT COALESCE(SUM(_amount), 0)
                                FROM sales
                                WHERE strftime('%Y-%m', CAST(_order_date AS DATE)) = '{ym}'
                                  AND _is_valid_order = true
                            """).fetchone()[0] or 0.0
                            rev_list.append(int(round(rev)))
                        answer_type, raw_val, confidence = "list", rev_list, 0.98
                    except Exception:
                        pass

            # D1. Customer Ranking
            if any(k in q_clean for k in ["khach", "ai_mua", "chi_tieu"]):
                try:
                    # by orders: "số đơn", "nhiều đơn", or buying "nhiều nhất" with no money word
                    is_by_order = any(k in q_clean for k in ["so_don", "nhieu_lan", "tinh_theo_so_don", "mua_nhieu_lan", "may_lan", "so_lan",
                                                             "mua_nhieu_don", "co_nhieu_don", "nhieu_don_nhat", "nhieu_don_hang_nhat",
                                                             "nhieu_bill_nhat", "nhieu_hoa_don_nhat"]) or (
                        any(k in q_clean for k in ["mua_nhieu_nhat", "mua_hang_nhieu_nhat"])
                        and not any(k in q_clean for k in ["tien", "chi_tieu", "chi_nhieu", "doanh"]))
                    order_clause = "COUNT(DISTINCT _order_id) DESC, _customer ASC" if is_by_order else "total_rev DESC, _customer ASC"
                    rows = ws.duckdb_conn.execute(f"""
                        SELECT _customer, SUM(_amount) as total_rev
                        FROM sales
                        WHERE {date_filter} AND _is_valid_order = true
                          AND LOWER(_customer) NOT IN ('khách lẻ', 'khach le', 'lẻ', 'le', 'kl', 'vãng lai', '')
                        GROUP BY _customer
                        ORDER BY {order_clause}
                        LIMIT {k_limit}
                    """).fetchall()
                    if rows:
                        items = [r[0] for r in rows]
                        if k_limit == 1 and expected_type == "string":
                            answer_type, raw_val, confidence = "string", items[0], 0.95
                        else:
                            answer_type, raw_val, confidence = "list", items, 0.95
                except Exception:
                    pass

            # D3. Supplier Ranking ("nhập nhiều tiền hàng nhất từ nhà cung cấp nào")
            if answer_type == "abstain" and any(k in q_clean for k in ["nha_cung_cap", "ncc", "nha_phan_phoi"]) and any(k in q_clean for k in ["nhap", "nhieu_nhat", "tien_hang", "nhat"]):
                if "phieu_nhap" in ws.tables and "nha_cung_cap" in ws.tables:
                    try:
                        date_col = next((c for c in ws.tables["phieu_nhap"].columns if "ngay" in c), "ngaynhapkho")
                        amt_col = next((c for c in ws.tables["phieu_nhap"].columns if "tong" in c or "gia_tri" in c or "tien" in c), "tonggiatrinhap")
                        sup_name_col = next((c for c in ws.tables["nha_cung_cap"].columns if "tengoi" in c or "ten" in c), "tengoi")
                        sup_id_col = next((c for c in ws.tables["nha_cung_cap"].columns if "manhacungcap" in c or "ma_ncc" in c), "manhacungcap")

                        row = ws.duckdb_conn.execute(f"""
                            SELECT n.{sup_name_col}
                            FROM phieu_nhap p
                            JOIN nha_cung_cap n ON p.{sup_id_col} = n.{sup_id_col}
                            WHERE {date_filter.replace('_order_date', f'p.{date_col}')}
                            GROUP BY n.{sup_name_col}
                            ORDER BY SUM(p.{amt_col}) DESC, n.{sup_name_col} ASC
                            LIMIT 1
                        """).fetchone()
                        if row and row[0]:
                            answer_type, raw_val, confidence = "string", row[0], 0.95
                    except Exception:
                        pass

            # D2. Product Ranking (Best-sellers with quy-doi unit conversion and tie-breaker)
            if answer_type == "abstain":
                try:
                    q_tbl = next((t for t in ws.tables.keys() if "quydoi" in t or "quy_doi" in t), None)
                    join_clause = f"LEFT JOIN {q_tbl} q ON LOWER(s._product) = LOWER(q.ten_san_pham) AND LOWER(s._unit) = LOWER(q.don_vi_quy_doi)" if q_tbl else ""
                    qty_expr = "s._qty * COALESCE(q.ti_le_quy_doi, 1.0)" if q_tbl else "COALESCE(s._base_qty, s._qty)"
                    
                    df_filter = date_filter.replace("_order_date", "s._order_date")
                    sql_rank = f"""
                        SELECT s._product, SUM({qty_expr}) as total_qty
                        FROM sales s
                        {join_clause}
                        WHERE {df_filter} AND s._is_valid_order = true AND LOWER(s._product) NOT LIKE '%phí phục vụ%'
                        GROUP BY s._product
                        ORDER BY total_qty DESC, s._product ASC
                        LIMIT {k_limit}
                    """
                    rows = ws.duckdb_conn.execute(sql_rank).fetchall()
                    if rows:
                        items = [r[0] for r in rows]
                        if k_limit == 1 and expected_type == "string":
                            answer_type, raw_val, confidence = "string", items[0], 0.95
                        else:
                            answer_type, raw_val, confidence = "list", items, 0.95
                except Exception:
                    pass

            # D3. Supplier Ranking ("nhập nhiều tiền hàng nhất từ nhà cung cấp nào")
            if answer_type == "abstain" and any(k in q_clean for k in ["nha_cung_cap", "ncc", "nha_phan_phoi"]) and any(k in q_clean for k in ["nhap", "nhieu_nhat", "tien_hang", "nhat"]):
                if "phieu_nhap" in ws.tables and "nha_cung_cap" in ws.tables:
                    try:
                        date_col = next((c for c in ws.tables["phieu_nhap"].columns if "ngay" in c), "ngaynhapkho")
                        amt_col = next((c for c in ws.tables["phieu_nhap"].columns if "tong" in c or "gia_tri" in c or "tien" in c), "tonggiatrinhap")
                        sup_name_col = next((c for c in ws.tables["nha_cung_cap"].columns if "tengoi" in c or "ten" in c), "tengoi")
                        sup_id_col = next((c for c in ws.tables["nha_cung_cap"].columns if "manhacungcap" in c or "ma_ncc" in c), "manhacungcap")

                        row = ws.duckdb_conn.execute(f"""
                            SELECT n.{sup_name_col}
                            FROM phieu_nhap p
                            JOIN nha_cung_cap n ON p.{sup_id_col} = n.{sup_id_col}
                            WHERE {date_filter.replace('_order_date', f'p.{date_col}')}
                            GROUP BY n.{sup_name_col}
                            ORDER BY SUM(p.{amt_col}) DESC, n.{sup_name_col} ASC
                            LIMIT 1
                        """).fetchone()
                        if row and row[0]:
                            answer_type, raw_val, confidence = "string", row[0], 0.95
                    except Exception:
                        pass

        # --- E. EXPECTED TYPE: NUMBER / GENERAL QUERIES ---
        if answer_type == "abstain":
            # E0.1 Mechanic / vehicle service queries (rulebook §6, Sửa xe)
            if "danhsachtho" in ws.tables:
                # 1. Mechanic commission (a named mechanic's commission, "hoa hồng")
                if any(k in q_clean for k in ["hoa_hong", "hue_hong"]):
                    if expected_type == "table":
                        try:
                            tho_list = ws.duckdb_conn.execute("SELECT ho_ten, hoa_hong FROM danhsachtho").fetchall()
                            res_rows = []
                            for (full_name, pct) in tho_list:
                                short_name = full_name.split()[-1]
                                rev = ws.duckdb_conn.execute(f"""
                                    SELECT SUM(_amount) FROM sales
                                    WHERE {date_filter} AND (LOWER(tho) LIKE '%{short_name.lower()}%' OR LOWER(tho) LIKE '%{strip_accents(short_name.lower())}%')
                                """).fetchone()[0] or 0.0
                                comm = int(round(rev * float(pct) / 100.0))
                                res_rows.append([full_name, comm])
                            res_rows.sort(key=lambda x: x[1], reverse=True)
                            answer_type, raw_val, confidence = "table", {"columns": ["tho", "hoa_hong"], "rows": res_rows}, 0.95
                        except Exception:
                            pass
                    else:
                        try:
                            tho_list = ws.duckdb_conn.execute("SELECT ho_ten, hoa_hong FROM danhsachtho").fetchall()
                            for (full_name, pct) in tho_list:
                                short_name = full_name.split()[-1]
                                if strip_accents(short_name.lower()) in q_clean or strip_accents(full_name.lower()) in q_clean:
                                    rev = ws.duckdb_conn.execute(f"""
                                        SELECT SUM(_amount) FROM sales
                                        WHERE {date_filter} AND (LOWER(tho) LIKE '%{short_name.lower()}%' OR LOWER(tho) LIKE '%{strip_accents(short_name.lower())}%')
                                    """).fetchone()[0] or 0.0
                                    comm = int(round(rev * float(pct) / 100.0))
                                    answer_type, raw_val, confidence = "number", comm, 0.95
                                    break
                        except Exception:
                            pass

                # 2. Mechanic vehicle count ("thợ X làm được bao nhiêu lượt xe")
                elif any(k in q_clean for k in ["luot_xe", "man_duoc_bao_nhieu", "lam_duoc_bao_nhieu", "duoc_bao_nhieu_luot"]) and any(k in q_clean for k in ["tho", "tho_"]):
                    try:
                        tho_list = ws.duckdb_conn.execute("SELECT ho_ten FROM danhsachtho").fetchall()
                        for (full_name,) in tho_list:
                            short_name = full_name.split()[-1]
                            if strip_accents(short_name.lower()) in q_clean or strip_accents(full_name.lower()) in q_clean:
                                cnt = ws.duckdb_conn.execute(f"""
                                    SELECT COUNT(*) FROM sales
                                    WHERE {date_filter} AND (LOWER(tho) LIKE '%{short_name.lower()}%' OR LOWER(tho) LIKE '%{strip_accents(short_name.lower())}%')
                                """).fetchone()[0] or 0
                                answer_type, raw_val, confidence = "number", cnt, 0.95
                                break
                    except Exception:
                        pass

                # 3. Vehicle count for one named service (how many vehicles got service X)
                elif any(k in q_clean for k in ["luot_xe", "bao_nhieu_luot_xe", "may_luot_xe"]):
                    for s_act in ["sua_dien", "thay_dau_lap", "thay_nhot", "ve_sinh_noi", "thay_lop", "va_xe", "thay_bugi", "nhong_xich"]:
                        s_norm = s_act.replace('_', ' ')
                        if s_act in q_clean or s_norm in q_clean:
                            try:
                                kw = s_norm.split()[-1]
                                cnt = ws.duckdb_conn.execute(f"""
                                    SELECT COUNT(*) FROM sales
                                    WHERE {date_filter} AND LOWER(lam_gi) LIKE '%{kw}%'
                                """).fetchone()[0] or 0
                                answer_type, raw_val, confidence = "number", cnt, 0.95
                                break
                            except Exception:
                                pass

                # 4. Average repair bill ("bình quân 1 phiếu sửa không tính xe bảo hành")
                elif any(k in q_clean for k in ["binh_quan", "trung_binh"]) and any(k in q_clean for k in ["phieu_sua", "xe", "sua_xe"]):
                    try:
                        avg_b = ws.duckdb_conn.execute(f"""
                            SELECT AVG(_amount) FROM sales
                            WHERE {date_filter} AND _amount > 0 AND (ghi_chu IS NULL OR LOWER(ghi_chu) NOT LIKE '%bảo hành%')
                        """).fetchone()[0] or 0.0
                        answer_type, raw_val, confidence = "number", int(round(avg_b)), 0.95
                    except Exception:
                        pass

            # E0.1b General Average Order Value (AOV - "giá trị trung bình một đơn tháng X")
            if answer_type == "abstain" and "sales" in ws.tables and (
                any(k in q_clean for k in [
                    "gia_tri_trung_binh", "trung_binh_mot_don", "tb_mot_don", "trung_binh_moi_don", 
                    "tb_1_don", "gia_tri_tb", "trung_binh_1_don", "trung_binh_don", "binh_quan_mot_don", "binh_quan_1_don",
                    "binh_quan_moi_order", "dthu_binh_quan", "doanh_thu_binh_quan", "mang_ve_nhieu_dthu"
                ]) or (any(k in q_clean for k in ["trung_binh", "binh_quan"]) and any(k in q_clean for k in ["moi_don", "mot_don", "moi_order", "mot_order"]))
            ):
                try:
                    # Check if customer group is specified in question
                    grp_filter = ""
                    sales_cols = [c[1] for c in ws.duckdb_conn.execute("PRAGMA table_info(sales)").fetchall()]
                    if "_customer_group" in sales_cols:
                        if any(k in q_clean for k in ["than_thiet", "khach_than_thiet", "nhom_than_thiet"]):
                            grp_filter = "AND LOWER(_customer_group) LIKE '%thiet%'"
                        elif any(k in q_clean for k in ["khach_si", "nhom_si", "ban_si"]):
                            grp_filter = "AND LOWER(_customer_group) LIKE '%si%'"
                        elif any(k in q_clean for k in ["khach_le", "nhom_le"]):
                            grp_filter = "AND (LOWER(_customer_group) LIKE '%le%' OR _customer_group = 'lẻ')"

                    avg_row = ws.duckdb_conn.execute(f"""
                        SELECT SUM(_amount), COUNT(DISTINCT _order_id)
                        FROM sales
                        WHERE {date_filter} AND _is_valid_order = true {grp_filter}
                    """).fetchone()
                    tot_rev = avg_row[0] or 0.0
                    tot_ord = avg_row[1] or 0
                    if tot_ord > 0:
                        aov = round(tot_rev / tot_ord)
                        answer_type, raw_val, confidence = "number", int(aov), 0.95
                except Exception:
                    pass

            # E0.1d Day Count Revenue Threshold Query ("tháng 12/2025 có mấy ngày doanh thu đạt 44.000.000 đồng trở lên", "số ngày có dthu ≥ X")
            if answer_type == "abstain" and "sales" in ws.tables and any(k in q_clean for k in ["so_ngay", "may_ngay", "bao_nhieu_ngay", "bao_nhiu_ngay"]) and (
                any(k in q_clean for k in ["dthu", "doanh_thu", "dat", "tu", "co"]) or any(s in q_raw for s in ["≥", ">=", "trở lên", "tro len"])
            ):
                try:
                    thresh = None
                    for token in re.findall(r'\b\d{1,3}(?:[.,]\d{3})+\b|\b\d{5,}\b', q_raw):
                        clean_num = int(re.sub(r'[.,]', '', token))
                        if clean_num > 10000:
                            thresh = clean_num
                            break
                    if thresh:
                        day_cnt = ws.duckdb_conn.execute(f"""
                            SELECT COUNT(*) FROM (
                                SELECT _order_date, SUM(_amount) as daily_rev
                                FROM sales
                                WHERE {date_filter} AND _is_valid_order = true
                                GROUP BY _order_date
                                HAVING SUM(_amount) >= {thresh}
                            ) sub
                        """).fetchone()[0] or 0
                        answer_type, raw_val, confidence = "number", int(day_cnt), 0.95
                        reason = f"Day count with rev >= {thresh}"
                except Exception:
                    pass

            # E0.1e Order Revenue Threshold Query ("tháng 7/2026 có bao nhiêu đơn có doanh thu từ 55.000đ trở lên", "số đơn có doanh thu ≥ 580.000")
            if answer_type == "abstain" and "sales" in ws.tables and any(k in q_clean for k in ["may_don", "bao_nhieu_don", "bao_nhiu_don", "so_don"]) and (
                any(k in q_clean for k in ["dthu_tu", "doanh_thu_tu", "tu", "gia_tri_tu", "dthu", "doanh_thu"]) or any(s in q_raw for s in ["≥", ">=", "trở lên", "tro len"])
            ):
                try:
                    thresh = None
                    for token in re.findall(r'\b\d{1,3}(?:[.,]\d{3})+\b|\b\d{5,}\b', q_raw):
                        clean_num = int(re.sub(r'[.,]', '', token))
                        if clean_num > 10000:
                            thresh = clean_num
                            break
                    if thresh:
                        ord_cnt = ws.duckdb_conn.execute(f"""
                            SELECT COUNT(*) FROM (
                                SELECT _order_id, SUM(_amount) as o_rev
                                FROM sales
                                WHERE {date_filter} AND _is_valid_order = true
                                GROUP BY _order_id
                                HAVING SUM(_amount) >= {thresh}
                            ) sub
                        """).fetchone()[0] or 0
                        answer_type, raw_val, confidence = "number", int(ord_cnt), 0.95
                        reason = f"Order threshold >= {thresh}"
                except Exception:
                    pass

            # E0.1e2 Specific Staff / Employee Revenue Query
            # e.g. "Tháng 1/2026 nhân viên mã NV003 bán được bao nhiêu tiền?"
            # e.g. "Xem giúp tháng 2/2026 tiền hàng các đơn do nhân viên mã NV002 bán cộng lại là bao nhiêu?"
            m_staff = re.search(r'\b(NV\d{3,4})\b', q_raw, re.I)
            if answer_type == "abstain" and m_staff and "sales" in ws.tables:
                try:
                    code = m_staff.group(1).upper()
                    sales_cols = [c[1] for c in ws.duckdb_conn.execute("PRAGMA table_info(sales)").fetchall()]
                    if "_seller" in sales_cols:
                        s_rev = ws.duckdb_conn.execute(f"""
                            SELECT SUM(_amount) FROM sales
                            WHERE {date_filter} AND _is_valid_order = true AND UPPER(_seller) = '{code}'
                        """).fetchone()[0]
                        if s_rev is not None and s_rev > 0:
                            answer_type, raw_val, confidence = "number", int(round(s_rev)), 0.95
                            reason = f"Staff revenue: {code}"
                except Exception:
                    pass

            # E0.1e3 Unit Quantity Sold ("hôm qua bán được bao nhiêu ly?", "tháng 5 bán được bao nhiêu chai?")
            if answer_type == "abstain" and "sales" in ws.tables and any(k in q_clean for k in [
                "bao_nhieu_ly", "may_ly", "so_ly", "bao_nhiu_ly",
                "bao_nhieu_chai", "so_chai", "may_chai",
                "bao_nhieu_lon", "so_lon", "may_lon",
                "bao_nhieu_hop", "so_hop", "may_hop",
                "bao_nhieu_goi", "so_goi", "may_goi"
            ]) and not any(k in q_clean for k in ["doanh_thu", "dthu", "tien", "gia_tri", "size_m", "size m", "size_l", "size l", "size_s", "size s"]):
                try:
                    prod_filter = ""
                    prods = [p[0] for p in ws.duckdb_conn.execute("SELECT DISTINCT _product FROM sales WHERE _product IS NOT NULL").fetchall()]
                    matched_p = None
                    max_len = 0
                    for p in prods:
                        if len(p) >= 4:
                            p_clean = strip_accents(p.lower())
                            if p_clean in q_clean and len(p_clean) > max_len:
                                matched_p = p
                                max_len = len(p_clean)
                    if matched_p:
                        prod_filter = f" AND LOWER(_product) = LOWER('{matched_p}')"
                    tot_qty = ws.duckdb_conn.execute(f"""
                        SELECT SUM(_base_qty) FROM sales
                        WHERE {date_filter} AND _is_valid_order = true {prod_filter}
                    """).fetchone()[0]
                    if tot_qty is not None and tot_qty > 0:
                        answer_type, raw_val, confidence = "number", int(round(tot_qty)), 0.95
                        reason = f"Unit quantity sold for {matched_p}" if matched_p else "Unit quantity sold"
                except Exception:
                    pass

            # E0.1f Customer Order Threshold ("bao nhiêu khách mua từ 4 đơn trở lên")

# E0.1c Order / Bill Count ("bữa qua có bao nhiêu đơn / hôm nay có bao nhiêu bill")
            if answer_type == "abstain" and "sales" in ws.tables and any(k in q_clean for k in [
                "bao_nhieu_don", "bao_nhiu_don", "bao_nhieu_ddown", "bao_nhiu_ddown", "may_don", 
                "bao_nhieu_bill", "bao_nhiu_bill", "co_bao_nhieu_hoa_don", "may_hoa_don", 
                "tong_cong_bao_nhiu_ddown", "tong_so_don", "so_luong_don", "co_bao_nhieu_bill",
                "co_bao_nhieeu_bill", "may_bill", "bao_nhieeu_bill"
            ]):
                try:
                    is_cancel_q = any(k in q_clean for k in ["bi_huy", "huy", "da_huy", "huy_don", "don_huy"])
                    cond_ord = "_is_cancelled = true" if is_cancel_q else "_is_valid_order = true"
                    ord_cnt = ws.duckdb_conn.execute(f"""
                        SELECT COUNT(DISTINCT _order_id)
                        FROM sales
                        WHERE {date_filter} AND {cond_ord}
                    """).fetchone()[0] or 0
                    answer_type, raw_val, confidence = "number", int(ord_cnt), 0.95
                except Exception:
                    pass

            # E0.1d Drink Size Count ("tháng 6/2025 quán bán ra tổng cộng mấy ly size M")
            if answer_type == "abstain" and "sales" in ws.tables and any(k in q_clean for k in ["size_m", "size m", "size_l", "size l", "size_s", "size s"]):
                try:
                    sz_match = "m" if any(k in q_clean for k in ["size_m", "size m"]) else ("l" if any(k in q_clean for k in ["size_l", "size l"]) else "s")
                    sz_pattern = f"%size {sz_match}%"
                    sz_cnt = ws.duckdb_conn.execute(f"""
                        SELECT SUM(_qty)
                        FROM sales
                        WHERE {date_filter} AND _is_valid_order = true 
                          AND (LOWER(_product) LIKE '{sz_pattern}' OR LOWER(_product) LIKE '%({sz_match})%' OR LOWER(_product) LIKE '%[{sz_match}]%' OR LOWER(_product) LIKE '% {sz_match}')
                    """).fetchone()[0] or 0.0
                    answer_type, raw_val, confidence = "number", int(round(sz_cnt)), 0.95
                except Exception:
                    pass

            # E0.1e Specific Product Sold Weight / Count ("số kg nếp cái hoa vàng bán được...")
            if answer_type == "abstain" and "sales" in ws.tables and any(k in q_clean for k in ["ban_duoc", "ban_dc", "ban_ra"]) and any(k in q_clean for k in ["kg", "soos_kg", "so_kg", "bao_nhieu_kg", "bn_kg"]):
                try:
                    for p_name in ws.tables["sales"]["_product"].dropna().unique():
                        p_clean = strip_accents(p_name.lower())
                        if len(p_clean) > 4 and p_clean in q_clean:
                            p_qty = ws.duckdb_conn.execute(f"""
                                SELECT SUM(_qty) FROM sales
                                WHERE {date_filter} AND _is_valid_order = true AND LOWER(_product) = '{p_name.lower()}'
                            """).fetchone()[0] or 0.0
                            answer_type, raw_val, confidence = "number", int(round(p_qty)), 0.95
                            break
                except Exception:
                    pass

            # E0.1g Days with Daily Revenue >= Threshold ("đếm số ngày trong tháng 5 mà doanh thu cả ngày từ 5.500.000 đồng trở lên")
            if answer_type == "abstain" and "sales" in ws.tables and any(k in q_clean for k in ["dem_so_ngay", "may_ngay", "bao_nhieu_ngay"]) and any(k in q_clean for k in ["doanh_thu_ca_ngay", "dthu_ca_ngay", "doanh_thu", "dthu"]) and any(k in q_clean for k in ["tro_len", "tu"]):
                try:
                    thresh = None
                    for token in re.findall(r'\b\d{1,3}(?:[.,]\d{3})+\b|\b\d{5,}\b', q_raw):
                        clean_num = int(re.sub(r'[.,]', '', token))
                        if clean_num > 10000:
                            thresh = clean_num
                            break
                    if thresh:
                        day_cnt = ws.duckdb_conn.execute(f"""
                            SELECT COUNT(*) FROM (
                                SELECT _order_date, SUM(_amount) as d_rev
                                FROM sales
                                WHERE {date_filter} AND _is_valid_order = true
                                GROUP BY _order_date
                                HAVING SUM(_amount) >= {thresh}
                            )
                        """).fetchone()[0] or 0
                        answer_type, raw_val, confidence = "number", int(day_cnt), 0.95
                except Exception:
                    pass

            # E0.1h Orders with Revenue >= Threshold ("tháng 12/2025 có mấy đơn có dthu từ 170.000 đồng trở lên")
            if answer_type == "abstain" and "sales" in ws.tables and any(k in q_clean for k in ["khach_mua_tu", "khach_hang_mua_tu", "khach_mua_tren", "co_nhieu_khach_mua_tu"]):
                try:
                    m_thresh = re.search(r'(\d+)[\s_]*(?:don|lần|lan)', q_clean) or re.search(r'(\d+)\s*đơn', q_raw.lower())
                    thresh_val = int(m_thresh.group(1)) if m_thresh else 4
                    cust_cnt = ws.duckdb_conn.execute(f"""
                        SELECT COUNT(*) FROM (
                            SELECT _customer, COUNT(DISTINCT _order_id) as n_orders
                            FROM sales
                            WHERE {date_filter} AND _is_valid_order = true
                              AND _customer IS NOT NULL AND TRIM(_customer) != ''
                              AND LOWER(TRIM(_customer)) NOT IN ('khách lẻ', 'khach le', 'khach_le', 'lẻ', 'le', 'khách vãng lai', 'khach vang lai', 'khach_vang_lai', 'kl', 'vl', 'nan', 'none', '')
                              AND LOWER(_customer) NOT LIKE '%khách lẻ%'
                              AND LOWER(_customer) NOT LIKE '%khach le%'
                              AND LOWER(_customer) NOT LIKE '%vãng lai%'
                              AND LOWER(_customer) NOT LIKE '%vang lai%'
                            GROUP BY _customer
                            HAVING COUNT(DISTINCT _order_id) >= {thresh_val}
                        )
                    """).fetchone()[0] or 0
                    answer_type, raw_val, confidence = "number", int(cust_cnt), 0.95
                except Exception:
                    pass

            # E0.2 Phone store trade-in and old phone queries (rulebook §6, Cửa hàng điện thoại)
            if answer_type == "abstain" and any("may_cu" in t or "thumaycu" in t for t in ws.tables):
                t_cu = next(t for t in ws.tables if "thumaycu" in t or "may_cu" in t)
                if any(k in q_clean for k in ["thu_may_cu", "tien_thu_may_cu", "khoan_tien_thu_may_cu"]):
                    try:
                        price_col = next(c for c in ws.tables[t_cu].columns if any(k in c for k in ["gia_thu", "tien", "gia"]))
                        date_col = next(c for c in ws.tables[t_cu].columns if any(k in c for k in ["ngay", "date"]))
                        val = ws.duckdb_conn.execute(f"""
                            SELECT SUM({price_col}) FROM {t_cu}
                            WHERE {date_filter.replace('_order_date', date_col)}
                        """).fetchone()[0] or 0.0
                        answer_type, raw_val, confidence = "number", int(round(val)), 0.95
                    except Exception:
                        pass

            # E0.3 Staff Sales / Orders ("nhân viên X bán được bao nhiêu tiền / bao nhiêu đơn")
            if answer_type == "abstain" and any(k in q_clean for k in ["nhan_vien", "nhan vien", "nv "]):
                try:
                    staff_df = None
                    for s_tbl in ["nhan_vien", "danhsachnhanvien", "nhanvien"]:
                        if s_tbl in ws.tables:
                            staff_df = ws.tables[s_tbl]
                            break

                    if staff_df is not None:
                        name_col = next((c for c in staff_df.columns if any(k in c for k in ["tengoi", "ten", "ho_ten", "ten_nv"])), None)
                        id_col = next((c for c in staff_df.columns if any(k in c for k in ["manhanvien", "ma_nv", "id_nv"])), None)
                        if name_col and id_col:
                            for _, srow in staff_df.iterrows():
                                s_name = str(srow[name_col])
                                s_clean = strip_accents(s_name.lower())
                                if len(s_clean) > 3 and (s_clean in q_clean or s_clean.replace(" ", "_") in q_clean):
                                    s_id = str(srow[id_col])
                                    # Revenue check
                                    if any(k in q_clean for k in ["bao_nhieu_tien", "doanh_thu", "tien", "dthu", "thu_duoc"]):
                                        val = ws.duckdb_conn.execute(f"""
                                            WITH dedup_ct AS (
                                                SELECT DISTINCT mahoadon, sothutu, mahanghoa, sl, slquydoi, giadonvi, trigia
                                                FROM chi_tiet_don
                                            )
                                            SELECT SUM(c.trigia)
                                            FROM dedup_ct c
                                            JOIN don_hang d ON c.mahoadon = d.mahoadon
                                            WHERE {date_filter.replace('_order_date', 'd.ngaylap')}
                                              AND d.{id_col} = '{s_id}' AND LOWER(d.tinhtrang) = 'completed'
                                        """).fetchone()[0] or 0
                                        if val == 0 and "sales" in ws.tables:
                                            # Fallback to sales table if available
                                            val = ws.duckdb_conn.execute(f"""
                                                SELECT SUM(_amount) FROM sales
                                                WHERE {date_filter} AND _is_valid_order = true
                                                  AND (LOWER(_customer) LIKE '%{s_clean}%' OR {id_col} = '{s_id}')
                                            """).fetchone()[0] or 0
                                        answer_type, raw_val, confidence = "number", int(val), 0.95
                                        break
                                    # Order count check
                                    elif any(k in q_clean for k in ["may_don", "bao_nhieu_don", "so_don"]):
                                        cnt = ws.duckdb_conn.execute(f"""
                                            SELECT COUNT(DISTINCT mahoadon) FROM don_hang
                                            WHERE {date_filter.replace('_order_date', 'ngaylap')}
                                              AND {id_col} = '{s_id}' AND LOWER(tinhtrang) = 'completed'
                                        """).fetchone()[0] or 0
                                        answer_type, raw_val, confidence = "number", cnt, 0.95
                                        break
                except Exception:
                    pass

            # E0. Average Order Revenue (Bình quân mỗi đơn)
            if answer_type == "abstain" and (
                any(k in q_clean for k in ["trung_binh_moi_don", "trung_binh_tren_mot_don", "binh_quan_moi_don", "binh_quan_1_don", "binh_quan_mot_don", "trung_binh_1_don", "binh_quan_mooix_don"])
                or ("trung_binh" in q_clean and any(k in q_clean for k in ["moi_don", "1_don", "mot_don"]))
            ):
                try:
                    sales_cols = ws.tables["sales"].columns if "sales" in ws.tables else []
                    extra_filter = ""
                    if "_customer_group" in sales_cols:
                        if any(k in q_clean for k in ["than_thiet", "nhom_than_thiet", "khach_than_thiet"]):
                            extra_filter += " AND (LOWER(_customer_group) LIKE '%thân thiết%' OR LOWER(_customer_group) LIKE '%than thiet%')"
                        elif any(k in q_clean for k in ["si", "nhom_si", "khach_si"]):
                            extra_filter += " AND (LOWER(_customer_group) LIKE '%sỉ%' OR LOWER(_customer_group) LIKE '%si%')"
                    
                    row = ws.duckdb_conn.execute(f"""
                        SELECT SUM(_amount), COUNT(DISTINCT _order_id)
                        FROM sales
                        WHERE {date_filter} AND _is_valid_order = true {extra_filter}
                    """).fetchone()
                    total_rev = row[0] or 0.0
                    order_cnt = row[1] or 0
                    if order_cnt > 0:
                        avg_val = int(round(total_rev / order_cnt))
                        answer_type, raw_val, confidence = "number", avg_val, 0.95
                except Exception:
                    pass

            # E1. Cancelled Orders Count
            is_asking_cancel = any(k in q_clean for k in ["huy", "huỷ", "cancel"]) and any(k in q_clean for k in ["don", "bill", "phieu", "don_hang"])
            if answer_type == "abstain" and is_asking_cancel and not any(k in q_clean for k in ["ti_le", "ty_le", "phan_tram", "%"]):
                try:
                    cnt = ws.duckdb_conn.execute(f"""
                        SELECT COUNT(DISTINCT _order_id)
                        FROM sales
                        WHERE {date_filter} AND _is_cancelled = true
                    """).fetchone()[0] or 0
                    answer_type, raw_val, confidence = "number", cnt, 0.95
                except Exception:
                    pass

            # E2. Product unit price (đơn giá / giá bán bao nhiêu)
            is_asking_price = any(k in q_clean for k in [
                "don_gia", "ddown_gia", "gia_bao_nhieu", "gia_ban_bao_nhieu", "don_gia_bao_nhieu", 
                "gia_mot", "gia_ban", "nhiu_tien_mot", "bao_nhieu_mot", "bao_nhiu_mot", 
                "bnhiu_tien_mot", "gia_la_bao_nhieu", "gia_san_pham", "gia_la_bn"
            ]) or ("gia" in q_clean and any(k in q_clean for k in ["bao_nhieu", "bao_nhiu", "bnhiu", "bn", "nhiu"]))
            if answer_type == "abstain" and is_asking_price and not any(k in q_clean for k in ["tong_gia_tri", "tong_tien"]):
                try:
                    prods = ws.duckdb_conn.execute("SELECT DISTINCT _product FROM sales LIMIT 500").fetchall()
                    prods.sort(key=lambda x: len(x[0]), reverse=True)
                    sz_suffix = "(l)" if "(l)" in q_raw.lower() or "size l" in q_raw.lower() else "(m)" if "(m)" in q_raw.lower() or "size m" in q_raw.lower() else "(s)" if "(s)" in q_raw.lower() or "size s" in q_raw.lower() else None
                    for (p_name,) in prods:
                        if sz_suffix and sz_suffix not in p_name.lower():
                            continue
                        p_clean = strip_accents(p_name.lower())
                        if len(p_clean) > 4 and p_clean in q_clean:
                            u_match = re.search(r'\b(gói|goi|chai|lon|hop|hộp|vien|viên|cai|cái|chiec|chiếc|kg|ly|thung|thùng)\b', q_raw.lower())
                            req_u = u_match.group(1) if u_match else None
                            p_rows = ws.duckdb_conn.execute(f"""
                                SELECT _product, _unit, 
                                       CASE WHEN _price > 0 THEN _price 
                                            WHEN _qty > 0 AND _amount > 0 THEN _amount / _qty 
                                            ELSE 0.0 END as price
                                FROM sales
                                WHERE {date_filter} AND LOWER(_product) = LOWER('{p_name}')
                            """).fetchall()
                            p_rows = [pr for pr in p_rows if pr[2] > 0]
                            if p_rows:
                                best_p = None
                                if req_u:
                                    for pr in sorted(p_rows, key=lambda x: x[2]):
                                        if strip_accents(req_u) in strip_accents(pr[1].lower()) or req_u in pr[1].lower():
                                            best_p = pr[2]
                                            break
                                if best_p is None:
                                    best_p = min(pr[2] for pr in p_rows)
                                answer_type, raw_val, confidence = "number", int(round(best_p)), 0.95
                                break
                except Exception:
                    pass

            # E3. Specific Product / Category Revenue / Quantity
            if answer_type == "abstain":
                try:
                    sales_cols = [col_info[1] for col_info in ws.duckdb_conn.execute("PRAGMA table_info(sales)").fetchall()]
                    matching_cat = None
                    if "_category" in sales_cols:
                        cats = ws.duckdb_conn.execute("SELECT DISTINCT _category FROM sales WHERE _category != ''").fetchall()
                        for (c_name,) in cats:
                            c_clean = strip_accents(c_name.lower())
                            if len(c_clean) > 3 and (c_clean in q_clean or c_clean.replace(' ', '_') in q_clean):
                                matching_cat = c_name
                                break

                    matching_act = None
                    if "_active_ingredient" in sales_cols and any(k in q_clean for k in ["hoat_chat", "hoat chat", "hoạt chất"]):
                        acts = ws.duckdb_conn.execute("SELECT DISTINCT _active_ingredient FROM sales WHERE _active_ingredient IS NOT NULL AND _active_ingredient != ''").fetchall()
                        for (a_name,) in acts:
                            a_clean = strip_accents(a_name.lower())
                            if a_clean in q_clean:
                                if not matching_act or len(a_clean) > len(strip_accents(matching_act.lower())):
                                    matching_act = a_name
                    if matching_act:
                        if any(k in q_clean for k in ["bao_nhieu_tien", "bnhiu_tien", "bao_nhiu_tien", "nhiu_tien", "bn_tien", "doanh_thu", "dthu", "thu_ve", "duoc_bao_nhieu_tien", "tieenf", "tien_ban", "kiem_duoc", "tong_tien", "tien"]):
                            val = ws.duckdb_conn.execute(f"""
                                SELECT SUM(_amount) FROM sales
                                WHERE {date_filter} AND _is_valid_order = true
                                  AND LOWER(_active_ingredient) = LOWER('{matching_act}')
                            """).fetchone()[0] or 0.0
                            answer_type, raw_val, confidence = "number", int(round(val)) if val == int(round(val)) else val, 0.95
                        elif any(k in q_clean for k in ["bao_nhieu", "may", "so_luong"]):
                            val = ws.duckdb_conn.execute(f"""
                                SELECT SUM(_qty) FROM sales
                                WHERE {date_filter} AND _is_valid_order = true
                                  AND LOWER(_active_ingredient) = LOWER('{matching_act}')
                            """).fetchone()[0] or 0.0
                            answer_type, raw_val, confidence = "number", int(val) if val == int(val) else val, 0.95
                    elif matching_cat and any(k in q_clean for k in ["nhom", "danh_muc", "loai_hang"]):
                        val = ws.duckdb_conn.execute(f"""
                            SELECT SUM(_amount) FROM sales
                            WHERE {date_filter} AND _is_valid_order = true
                              AND LOWER(_category) = LOWER('{matching_cat}')
                        """).fetchone()[0] or 0.0
                        answer_type, raw_val, confidence = "number", val, 0.95
                    else:
                        prods = ws.duckdb_conn.execute("SELECT DISTINCT _product FROM sales LIMIT 500").fetchall()
                        matching_prod = None
                        max_len = 0
                        sz_suffix = "(l)" if "(l)" in q_raw.lower() or "size l" in q_raw.lower() else "(m)" if "(m)" in q_raw.lower() or "size m" in q_raw.lower() else "(s)" if "(s)" in q_raw.lower() or "size s" in q_raw.lower() else None
                        for (p_name,) in prods:
                            if sz_suffix and sz_suffix not in p_name.lower():
                                continue
                            p_clean = strip_accents(p_name.lower())
                            if len(p_clean) > 4 and p_clean in q_clean:
                                if len(p_clean) > max_len:
                                    matching_prod = p_name
                                    max_len = len(p_clean)
                        if matching_prod:
                            # Revenue check
                            if any(k in q_clean for k in ["bao_nhieu_tien", "bnhiu_tien", "bao_nhiu_tien", "nhiu_tien", "bn_tien", "doanh_thu", "dthu", "thu_ve", "duoc_bao_nhieu_tien", "tieenf", "tien_ban", "kiem_duoc", "tong_tien", "tien"]):
                                val = ws.duckdb_conn.execute(f"""
                                    SELECT SUM(_amount) FROM sales
                                    WHERE {date_filter} AND _is_valid_order = true
                                      AND LOWER(_product) = LOWER('{matching_prod}')
                                """).fetchone()[0] or 0.0
                                answer_type, raw_val, confidence = "number", val, 0.95
                            # Quantity check
                            elif any(k in q_clean for k in ["bao_nhieu", "may", "so_luong", "bnhiu_kg", "bao_nhieu_kg", "vien", "hop", "goi", "chai", "lon"]):
                                qty_field = "_base_qty" if "_base_qty" in sales_cols and any(u in q_clean for u in ["vien", "cai", "lon", "ly", "chai", "so_luong_le"]) else "_qty"
                                val = ws.duckdb_conn.execute(f"""
                                    SELECT SUM({qty_field}) FROM sales
                                    WHERE {date_filter} AND _is_valid_order = true
                                      AND LOWER(_product) = LOWER('{matching_prod}')
                                """).fetchone()[0] or 0.0
                                answer_type, raw_val, confidence = "number", int(val) if val == int(val) else val, 0.95
                except Exception:
                    pass

            # E3.4 Top customer by order count (e.g. "ai là khách mua nhiều lần nhất, tính theo số đơn?")
            if answer_type == "abstain" and any(k in q_clean for k in ["mua_nhieu_lan_nhat", "nhieu_don_nhat", "tinh_theo_so_don", "so_don_nhieu_nhat", "khach_mua_nhieu_don_nhat"]):
                try:
                    top_cust_row = ws.duckdb_conn.execute(f"""
                        SELECT _customer
                        FROM sales
                        WHERE {date_filter} AND _is_valid_order = true
                          AND LOWER(_customer) NOT IN ('khách lẻ', 'khach le', 'khach_le', 'khách vãng lai', 'khach vang lai', '')
                        GROUP BY _customer
                        ORDER BY COUNT(DISTINCT _order_id) DESC, _customer ASC
                        LIMIT 1
                    """).fetchone()
                    if top_cust_row and top_cust_row[0]:
                        answer_type, raw_val, confidence = "string", top_cust_row[0], 0.95
                except Exception:
                    pass

            # E3.45 Unsold products count / list / string ("mấy mặt hàng ế, bán ko dc món nào", "hàng nào chưa bán được")
            if answer_type == "abstain" and any(k in q_clean for k in ["mat_hang_e", "hang_e", "mon_e", "ban_ko_dc_mon_nao", "khong_ban_duoc", "chua_ban_duoc", "khong_ban_dc", "khong_ban_ra_dc", "khong_ban_ra_duoc", "khong_ban_ra", "khong_ban_dc_cai_nao", "khong_ban_ra_dc_cai_nao"]):
                try:
                    sold_prods = ws.duckdb_conn.execute(f"""
                        SELECT DISTINCT _product FROM sales
                        WHERE {date_filter} AND _is_valid_order = true
                    """).fetchall()
                    sold_set = {p[0] for p in sold_prods if p[0]}
                    all_prods = set()
                    for tname, tbl in ws.tables.items():
                        if any(k in tname.lower() for k in ["danh_sach_hang_hoa", "danhsachsanpham", "danh_sach_san_pham", "san_pham", "hang_hoa"]):
                            p_col = next((c for c in tbl.columns if any(k in c.lower() for k in ["ten_hang_hoa", "ten_hang", "ten_san_pham", "ten_sp", "ten", "product_name"])), None)
                            if p_col:
                                all_prods.update(tbl[p_col].dropna().unique())
                    if not all_prods:
                        all_prods = {p[0] for p in ws.duckdb_conn.execute("SELECT DISTINCT _product FROM sales").fetchall() if p[0]}
                    unsold_items = sorted(list(all_prods - sold_set))
                    if expected_type == "number" or any(k in q_clean for k in ["may", "bao_nhieu", "tong_cong"]):
                        answer_type, raw_val, confidence = "number", len(unsold_items), 0.95
                    elif expected_type == "list":
                        answer_type, raw_val, confidence = "list", unsold_items, 0.95
                    elif expected_type == "string" and unsold_items:
                        answer_type, raw_val, confidence = "string", unsold_items[0], 0.95
                except Exception:
                    pass

            # E3.5 Customer Order Threshold Count ("khách mua từ K đơn trong tháng có mấy người")
            if answer_type == "abstain":
                m_cust_thresh = re.search(r"khach[_\s]+(?:hang[_\s]+)?mua[_\s]+(?:tu[_\s]+|it[_\s]+nhat[_\s]+)(\d+)[_\s]+(?:don|dong|dongs|dh)", q_clean)
                if not m_cust_thresh:
                    m_cust_thresh = re.search(r"mua[_\s]+(?:tu[_\s]+|it[_\s]+nhat[_\s]+)(\d+)[_\s]+(?:don|dong|dongs|dh)", q_clean)
                if m_cust_thresh and any(k in q_clean for k in ["may_nguoi", "bao_nhieu_nguoi", "may_khach", "bao_nhieu_khach", "bnhiu_nguoi", "bnhiu_khach"]):
                    try:
                        k_val = int(m_cust_thresh.group(1))
                        cnt = ws.duckdb_conn.execute(f"""
                            SELECT COUNT(*) FROM (
                                SELECT _customer
                                FROM sales
                                WHERE {date_filter} AND _is_valid_order = true
                                  AND _customer IS NOT NULL AND TRIM(_customer) != ''
                                  AND LOWER(TRIM(_customer)) NOT IN ('khách lẻ', 'khach le', 'khach_le', 'khách vãng lai', 'khach vang lai', 'khach_vang_lai', 'kl', 'vl', 'nan', 'none', 'null')
                                  AND LOWER(_customer) NOT LIKE '%khách lẻ%'
                                  AND LOWER(_customer) NOT LIKE '%khach le%'
                                  AND LOWER(_customer) NOT LIKE '%vãng lai%'
                                  AND LOWER(_customer) NOT LIKE '%vang lai%'
                                GROUP BY _customer
                                HAVING COUNT(DISTINCT _order_id) >= {k_val}
                            )
                        """).fetchone()[0] or 0
                        answer_type, raw_val, confidence = "number", cnt, 0.95
                    except Exception:
                        pass

            # E3.6 Items present in >= N orders ("có bao nhiêu mặt hàng có mặt trong ít nhất N đơn")
            if answer_type == "abstain":
                m_item_orders = re.search(r"(?:mon|mat_hang|san_pham|hang)[_\s]+(?:xuat_hien|co_mat|ban_duoc)?[_\s]+(?:trong[_\s]+)?(?:tu[_\s]+|it[_\s]+nhat[_\s]+)(\d+)[_\s]+(?:don|dh)", q_clean)
                if not m_item_orders:
                    m_item_orders = re.search(r"co_mat[_\s]+trong[_\s]+(?:tu[_\s]+|it[_\s]+nhat[_\s]+)(\d+)[_\s]+(?:don|dh)", q_clean)
                if m_item_orders and any(k in q_clean for k in ["bao_nhieu", "bnhiu", "may_mat_hang", "may_mon", "may_san_pham", "bao_nhieu_mat_hang"]):
                    try:
                        n_val = int(m_item_orders.group(1))
                        cnt = ws.duckdb_conn.execute(f"""
                            SELECT COUNT(*) FROM (
                                SELECT _product
                                FROM sales
                                WHERE {date_filter} AND _is_valid_order = true
                                  AND _product IS NOT NULL AND _product != ''
                                GROUP BY _product
                                HAVING COUNT(DISTINCT _order_id) >= {n_val}
                            )
                        """).fetchone()[0] or 0
                        answer_type, raw_val, confidence = "number", cnt, 0.95
                    except Exception:
                        pass

            # E3.7 Days with Daily Revenue >= X ("bn ngày quán mình bán được từ 40tr trở lên")
            if answer_type == "abstain":
                m_days_rev = re.search(r"(?:bn|bao_nhieu|may)[_\s]+ngay[_\s]+.*?(?:ban_dc|dthu|doanh_thu|tien_ban)?[_\s]+tu[_\s]+(\d+)[_\s]*(tr|trieu|k|ty)?[_\s]+(?:tro_len|tro_di)", q_clean)
                if m_days_rev:
                    try:
                        num_base = float(m_days_rev.group(1))
                        mult = m_days_rev.group(2) or ""
                        if mult in ["tr", "trieu"]:
                            thresh_amt = num_base * 1e6
                        elif mult == "k":
                            thresh_amt = num_base * 1e3
                        elif mult == "ty":
                            thresh_amt = num_base * 1e9
                        else:
                            thresh_amt = num_base if num_base > 1000 else num_base * 1e6

                        cnt = ws.duckdb_conn.execute(f"""
                            SELECT COUNT(*) FROM (
                                SELECT _order_date, SUM(_amount) AS day_rev
                                FROM sales
                                WHERE {date_filter} AND _is_valid_order = true
                                GROUP BY _order_date
                                HAVING SUM(_amount) >= {thresh_amt}
                            )
                        """).fetchone()[0] or 0
                        answer_type, raw_val, confidence = "number", cnt, 0.95
                    except Exception:
                        pass

            # E3.8 Orders with Total Value >= X ("bao nhiêu đơn có tiền hàng đạt 41.000 đồng trở lên")
            if answer_type == "abstain":
                m_ord_thresh = re.search(r"(?:bao_nhieu|bnhiu|may)[_\s]+don[_\s]+.*?(?:dat|tu|it_nhat)[_\s]+(\d+)[_\s]*(tr|trieu|k|dong|d)?", q_clean)
                if not m_ord_thresh:
                    m_ord_thresh = re.search(r"(?:don[_\s]+co[_\s]+)?(?:tien_hang|tong_tien|gia_tri)[_\s]+(?:dat|tu|it_nhat)[_\s]+(\d+)[_\s]*(tr|trieu|k|dong|d)?", q_clean)
                if m_ord_thresh and any(k in q_clean for k in ["bao_nhieu_don", "may_don", "bnhiu_don", "bao_nhieu"]):
                    try:
                        base_val = float(m_ord_thresh.group(1))
                        unit_str = m_ord_thresh.group(2) or ""
                        if unit_str in ["tr", "trieu"]:
                            thresh_val = base_val * 1e6
                        elif unit_str == "k":
                            thresh_val = base_val * 1e3
                        else:
                            thresh_val = base_val

                        cnt = ws.duckdb_conn.execute(f"""
                            SELECT COUNT(*) FROM (
                                SELECT _order_id, SUM(_amount)
                                FROM sales
                                WHERE {date_filter} AND _is_valid_order = true
                                GROUP BY _order_id
                                HAVING SUM(_amount) >= {thresh_val}
                            )
                        """).fetchone()[0] or 0
                        answer_type, raw_val, confidence = "number", cnt, 0.95
                    except Exception:
                        pass

            # E3.9 Net Import (Số nhập trừ số bán)
            if answer_type == "abstain" and any(k in q_clean for k in ["nhap_tru_so_ban", "nhap_tru_ban", "nhap_tru_di_so_ban"]):
                try:
                    prods = ws.duckdb_conn.execute("SELECT DISTINCT _product FROM sales LIMIT 500").fetchall()
                    matching_prod = None
                    max_len = 0
                    for (p_name,) in prods:
                        p_clean = strip_accents(p_name.lower())
                        if len(p_clean) > 4 and p_clean in q_clean:
                            if len(p_clean) > max_len:
                                matching_prod = p_name
                                max_len = len(p_clean)
                    if matching_prod and "chi_tiet_nhap" in ws.tables and "phieu_nhap" in ws.tables:
                        nhap_val = ws.duckdb_conn.execute(f"""
                            SELECT SUM(c.slquydoi)
                            FROM chi_tiet_nhap c
                            JOIN phieu_nhap p ON c.maphieunhap = p.maphieunhap
                            JOIN san_pham sp ON c.mahanghoa = sp.mahanghoa
                            WHERE {date_filter.replace('_order_date', 'p.ngaynhapkho')}
                              AND LOWER(sp.tengoi) = LOWER('{matching_prod}')
                        """).fetchone()[0] or 0
                        ban_val = ws.duckdb_conn.execute(f"""
                            SELECT SUM(_qty)
                            FROM sales
                            WHERE {date_filter} AND _is_valid_order = true
                              AND LOWER(_product) = LOWER('{matching_prod}')
                        """).fetchone()[0] or 0
                        answer_type, raw_val, confidence = "number", int(nhap_val - ban_val), 0.95
                except Exception:
                    pass

            # E3.95 Customer Group Revenue Share (%)
            if answer_type == "abstain" and expected_type == "percent" and any(k in q_clean for k in ["nhom_than_thiet", "than_thiet", "nhom_si", "khach_si"]):
                try:
                    sales_cols = ws.tables["sales"].columns if "sales" in ws.tables else []
                    if "_customer_group" in sales_cols:
                        cg_filter = ""
                        if any(k in q_clean for k in ["than_thiet", "nhom_than_thiet"]):
                            cg_filter = "(LOWER(_customer_group) LIKE '%thân thiết%' OR LOWER(_customer_group) LIKE '%than thiet%')"
                        elif any(k in q_clean for k in ["si", "nhom_si", "khach_si"]):
                            cg_filter = "(LOWER(_customer_group) LIKE '%sỉ%' OR LOWER(_customer_group) LIKE '%si%')"
                        if cg_filter:
                            cg_rev = ws.duckdb_conn.execute(f"""
                                SELECT SUM(_amount) FROM sales
                                WHERE {date_filter} AND _is_valid_order = true AND {cg_filter}
                            """).fetchone()[0] or 0.0
                            tot_rev = ws.duckdb_conn.execute(f"""
                                SELECT SUM(_amount) FROM sales
                                WHERE {date_filter} AND _is_valid_order = true
                            """).fetchone()[0] or 0.0
                            if tot_rev > 0:
                                pct = round((cg_rev / tot_rev) * 100.0, 2)
                                answer_type, raw_val, confidence = "percent", pct, 0.95
                except Exception:
                    pass

            # E4. Order Count
            if answer_type == "abstain" and any(k in q_clean for k in [
                "may_don", "bao_nhieu_don", "so_don", "so_luong_don",
                "bnhiu_dh", "bao_nhieu_dh", "may_dh", "bnhiu_don",
                "tong_so_don", "tong_cong_bnhiu_dh", "tong_cong_bnhiu_don", "tong_so_luong_don"
            ]):
                try:
                    cnt = ws.duckdb_conn.execute(f"""
                        SELECT COUNT(DISTINCT _order_id)
                        FROM sales
                        WHERE {date_filter} AND _is_valid_order = true
                    """).fetchone()[0] or 0
                    answer_type, raw_val, confidence = "number", cnt, 0.95
                except Exception:
                    pass

            # E5. Total Revenue (Doanh thu)
            if answer_type == "abstain" and any(k in q_clean for k in [
                "doanh_thu", "dthu", "tong_dthu", "revenue", "ban_duoc_bao_nhieu", 
                "thu_ve_bao_nhieu", "tien_hang", "tong_doanh_thu", "bao_nhieu_tien", 
                "bnhiu_tien", "bn_tien", "nhieu_tien", "doanhso", "tong_tien", "kiem_duoc", "thu_duoc", "tien_ban"
            ]):
                try:
                    extra_filter = ""
                    sales_cols = [col_info[1] for col_info in ws.duckdb_conn.execute("PRAGMA table_info(sales)").fetchall()]
                    q_padded = f"_{q_clean}_"
                    if "_channel" in sales_cols:
                        if any(f"_{k}_" in q_padded for k in ["tai_quay", "ban_tai_quay", "tai_cua_hang"]):
                            extra_filter += " AND (LOWER(_channel) IN ('store', 'tai quay', 'quay') OR LOWER(_channel) LIKE '%quay%')"
                        elif any(f"_{k}_" in q_padded for k in ["dien_thoai", "qua_dien_thoai"]):
                            extra_filter += " AND (LOWER(_channel) IN ('phone', 'dien thoai') OR LOWER(_channel) LIKE '%thoai%')"
                        elif any(f"_{k}_" in q_padded for k in ["zalo", "zalo_oa", "qua_zalo"]):
                            extra_filter += " AND (LOWER(_channel) IN ('zalo_oa', 'zalo') OR LOWER(_channel) LIKE '%zalo%')"
                    if "_payment_method" in sales_cols:
                        if any(f"_{k}_" in q_padded for k in ["cod", "thu_ho"]):
                            extra_filter += " AND LOWER(_payment_method) LIKE '%cod%'"
                        elif any(f"_{k}_" in q_padded for k in ["tien_mat", "tm", "tien_tuoi"]):
                            extra_filter += " AND (LOWER(_payment_method) LIKE '%tiền mặt%' OR LOWER(_payment_method) LIKE '%tien mat%' OR LOWER(_payment_method) IN ('cash', 'tm'))"
                        elif any(f"_{k}_" in q_padded for k in ["chuyen_khoan", "ck"]):
                            extra_filter += " AND (LOWER(_payment_method) LIKE '%chuyển khoản%' OR LOWER(_payment_method) LIKE '%chuyen khoan%' OR LOWER(_payment_method) IN ('transfer', 'ck'))"
                    if "_customer_group" in sales_cols:
                        if any(f"_{k}_" in q_padded for k in ["nhom_than_thiet", "khach_than_thiet", "than_thiet"]):
                            extra_filter += " AND (LOWER(_customer_group) LIKE '%thân thiết%' OR LOWER(_customer_group) LIKE '%than thiet%')"
                        elif any(f"_{k}_" in q_padded for k in ["nhom_si", "khach_si", "khach_nhom_si", "nhom_buon"]):
                            extra_filter += " AND (LOWER(_customer_group) LIKE '%sỉ%' OR LOWER(_customer_group) LIKE '%si%')"

                    total_rev = ws.duckdb_conn.execute(f"""
                        SELECT SUM(_amount)
                        FROM sales
                        WHERE {date_filter} AND _is_valid_order = true {extra_filter}
                    """).fetchone()[0] or 0.0
                    answer_type, raw_val, confidence = "number", total_rev, 0.95
                except Exception:
                    pass

        # =========================================================================
        # E6. NEURAL FALLBACK VIA FINE-TUNED QWEN (When symbolic solver abstains)
        # =========================================================================
        if answer_type == "abstain" and self.llm_client is not None and getattr(self.llm_client, "_is_loaded", False):
            try:
                schema_summary = {
                    tbl: [c for c in df.columns if not c.startswith("_")][:10]
                    for tbl, df in ws.tables.items()
                }
                llm_res = self.llm_client.predict_typed_ir(
                    question=q_raw,
                    business_id=ws.biz_id,
                    as_of_date=as_of_date,
                    table_names=list(ws.tables.keys()),
                    schema_summary=schema_summary
                )
                if llm_res and isinstance(llm_res, dict):
                    # 1. Unanswerable Detection from LLM Plan
                    if llm_res.get("is_unanswerable") is True or llm_res.get("intent") == "unanswerable" or llm_res.get("expected_type") == "unanswerable":
                        answer_type, raw_val, confidence, reason = "unanswerable", None, 0.95, "LLM Plan: unanswerable"
                    else:
                        # 2. Plan-guided Table Execution
                        tgt_tbl = llm_res.get("target_table")
                        t_filt = llm_res.get("time_filter") or {}
                        s_d = t_filt.get("start_date")
                        e_d = t_filt.get("end_date")
                        
                        if tgt_tbl and tgt_tbl in ws.tables and s_d and e_d:
                            t_df = ws.tables[tgt_tbl]
                            d_col = next((c for c in t_df.columns if any(k in c for k in ["ngay", "date", "thoi_gian", "time"])), None)
                            if d_col:
                                dates = pd.to_datetime(t_df[d_col], errors="coerce").dt.strftime("%Y-%m-%d")
                                sub = t_df[(dates >= str(s_d)) & (dates <= str(e_d))]
                                aggregation = str(llm_res.get("aggregation") or llm_res.get("metric") or llm_res.get("intent") or "").lower()
                                if "count" in aggregation or "number_of" in aggregation or aggregation in {"order_count", "count_records"}:
                                    raw_val = int(len(sub))
                                    answer_type, confidence, reason = "number", 0.90, f"LLM Plan Execution ({tgt_tbl}, COUNT)"
                                else:
                                    m_col = next((c for c in sub.columns if any(k in c.lower() for k in ["can_tra_ncc", "tong_tien_hang", "thanh_tien", "tong_tien", "gia_tri", "_amount"])), None)
                                    if m_col:
                                        values = pd.to_numeric(sub[m_col], errors="coerce").fillna(0)
                                        raw_val = int(round(float(values.sum())))
                                        answer_type, confidence, reason = "number", 0.90, f"LLM Plan Execution ({tgt_tbl}.{m_col}, SUM)"

                        # A plan without an executable table/aggregation is abstained safely.
            except Exception:
                pass

        # =========================================================================
        # P0 TYPE-CONSISTENCY SAFEGUARD
        # =========================================================================
        # Last-resort deterministic table renderer for debt ranking.  Some
        # legacy handlers classify "5 khách ... mỗi người còn nợ" as a list;
        # the rulebook requires a table with the amount column.
        if expected_type == "table" and answer_type != "table" and "khach" in q_clean and any(k in q_clean for k in ["con_no", "no_nhieu", "cong_no"]):
            try:
                sdf = ws.tables.get("sales_canonical", ws.tables.get("sales"))
                if sdf is not None and {"_order_date", "_order_id", "_debt", "_customer"}.issubset(sdf.columns):
                    x = sdf[pd.to_datetime(sdf["_order_date"], errors="coerce").dt.strftime("%Y-%m-%d") <= str(scope.end_date)].sort_values("_order_date").drop_duplicates("_order_id", keep="last").copy()
                    if "_payment_method" in x.columns:
                        method = x["_payment_method"].map(lambda v: strip_accents(v).lower() if pd.notna(v) else "")
                        if method.str.contains("no|debt|ghi", regex=True).any():
                            x = x[method.str.contains("no|debt|ghi", regex=True)]
                    pay = ws.tables.get("thanh_toan")
                    if pay is not None:
                        pay_order = next((c for c in ["so_hd", "mahoadon", "ma_hoa_don"] if c in pay.columns), None)
                        pay_amount = next((c for c in ["tien", "sotienthu", "so_tien"] if c in pay.columns), None)
                        pay_date = next((c for c in ["thoi_gian_thu", "ngaygiothu", "ngay_thu"] if c in pay.columns), None)
                        if pay_order and pay_amount and pay_date:
                            pdates = pd.to_datetime(pay[pay_date], errors="coerce").dt.strftime("%Y-%m-%d")
                            p = pay[pdates <= str(scope.end_date)]
                            paid = p.groupby(pay_order)[pay_amount].apply(lambda s: s.map(parse_numeric).sum())
                            x["_debt_at"] = x.apply(lambda r: parse_numeric(r["_order_total"]) - float(paid.get(r["_order_id"], 0.0)), axis=1)
                        else:
                            x["_debt_at"] = x["_debt"].map(parse_numeric)
                    else:
                        x["_debt_at"] = x["_debt"].map(parse_numeric)
                    x = x[x["_debt_at"] > 0]
                    key = "_customer_id" if "_customer_id" in x.columns and x["_customer_id"].notna().any() else "_customer"
                    walk = x[key].map(lambda v: strip_accents(v).lower() if pd.notna(v) else "").isin(WALK_IN_CUSTOMERS | {"khach le", ""})
                    m_top = re.search(r"(?:top[_\s]*)?(\d+)[_\s]*khach", q_clean)
                    k = int(m_top.group(1)) if m_top else 3
                    g = x.loc[~walk].groupby(key, dropna=True).agg(_debt=("_debt_at", "sum"), _name=("_customer", "first")).sort_values("_debt", ascending=False).head(k)
                    answer_type, raw_val, confidence = "table", {"columns": ["khach_hang", "so_tien_no"], "rows": [[str(r["_name"]), int(round(r["_debt"]))] for _, r in g.iterrows()]}, 0.90
                    reason = "Generic customer debt ranking"
            except Exception:
                pass

        # The type guard and the DPC sanity check live in one place: this block
        # duplicates them, and the copy had drifted (it could emit a bare
        # "abstain" without the reason the trust table keys on).
        return self._enforce_type_guard(answer_type, raw_val, confidence, reason, expected_type, ws, q_raw)
