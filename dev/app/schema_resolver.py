"""
LitE-SQL Schema Retriever & Semantic Schema Linking Module
==========================================================
Inspired by LitE-SQL (EACL 2026):
A lightweight, offline vector- & semantics-based schema linker.
Provides:
1. Table/Column Semantic Profiling (detects roles: order_header, order_detail, purchase, staff, customer, debt, inventory).
2. Hard-negative separation (e.g., distinguishing purchase unit price vs sales unit price).
3. Whitelisted schema retrieval for questions to eliminate table/column hallucinations.
"""

import re
import math
from typing import Dict, List, Tuple, Any, Optional
import pandas as pd
from app.ingestion import strip_accents, BusinessWorkspace

# Canonical domain keywords for contrastive role assignment
DOMAIN_TAXONOMY = {
    "sales": [
        "ban", "ban_hang", "don_hang", "hoa_don", "doanh_thu", "khach_mua", 
        "order", "bill", "thanh_toan", "khach_dat", "ban_duoc", "tien_ban"
    ],
    "purchase": [
        "nhap", "nhap_hang", "phieu_nhap", "mua_hang", "ncc", "nha_cung_cap", 
        "tien_nhap", "gia_nhap", "nhap_kho", "nha_phan_phoi"
    ],
    "staff": [
        "nhan_vien", "nv", "tho", "nguoi_ban", "nguoi_tao", "nhanvien", "ky_thuat"
    ],
    "customer": [
        "khach_hang", "khach", "doi_tac", "kh", "khach_le", "khach_si", "makhachhang"
    ],
    "debt": [
        "cong_no", "so_no", "con_no", "no_lai", "ghi_no", "tra_gop", "tra_no", 
        "con_phai_thu", "conphaithu", "no_xau"
    ],
    "inventory": [
        "ton_kho", "the_kho", "lo_hang", "hsd", "han_su_dung", "can_date", 
        "het_han", "ton", "kho", "nhap_xuat_ton"
    ]
}

def tokenize_vietnamese(text: str) -> List[str]:
    """Tokenizes text into clean accent-stripped word tokens."""
    clean = strip_accents(text.lower())
    clean = re.sub(r"[^\w\s]", " ", clean)
    tokens = [w for w in clean.split() if len(w) > 1]
    return tokens

def compute_bm25_score(query_tokens: List[str], doc_tokens: List[str], avg_dl: float = 10.0, k1: float = 1.5, b: float = 0.75) -> float:
    """Computes BM25 lexical similarity score offline."""
    if not query_tokens or not doc_tokens:
        return 0.0
    doc_len = len(doc_tokens)
    score = 0.0
    for q in query_tokens:
        tf = doc_tokens.count(q)
        if tf > 0:
            numerator = tf * (k1 + 1)
            denominator = tf + k1 * (1 - b + b * (doc_len / avg_dl))
            score += (numerator / denominator)
    return score

class LitESchemaResolver:
    """
    Offline Schema Retriever & Semantic Schema Graph Builder.
    """
    def __init__(self, ws: BusinessWorkspace):
        self.ws = ws
        self.table_profiles: Dict[str, Dict[str, Any]] = {}
        self._profile_workspace()

    def _profile_workspace(self):
        """Profiles each table and its columns in the workspace."""
        for tbl_name, df in self.ws.tables.items():
            if tbl_name.startswith("_"):
                continue
            cols = [c for c in df.columns if not c.startswith("_")]
            tbl_clean = strip_accents(tbl_name.lower())
            
            # Identify semantic domain
            domain_scores = {}
            for dom, kws in DOMAIN_TAXONOMY.items():
                s = sum(1 for kw in kws if kw in tbl_clean or any(kw in c.lower() for c in cols))
                domain_scores[dom] = s
            best_domain = max(domain_scores, key=domain_scores.get) if max(domain_scores.values()) > 0 else "general"

            col_tokens = {}
            for c in cols:
                col_clean = strip_accents(c.lower())
                col_tokens[c] = tokenize_vietnamese(col_clean)

            self.table_profiles[tbl_name] = {
                "columns": cols,
                "domain": best_domain,
                "tokens": tokenize_vietnamese(tbl_clean) + [t for ct in col_tokens.values() for t in ct],
                "col_tokens": col_tokens,
                "row_count": len(df)
            }

    def retrieve_relevant_schema(self, question: str, top_k_tables: int = 4) -> Dict[str, List[str]]:
        """
        LitE-SQL Core: Returns the filtered schema containing only the top-K most relevant
        tables and top relevant columns, avoiding cross-domain confusion.
        """
        q_clean = strip_accents(question.lower())
        q_tokens = tokenize_vietnamese(q_clean)
        
        # 1. Identify primary question intent domain
        target_domain = None
        if any(k in q_clean for k in ["nhap", "phieu_nhap", "nha_cung_cap", "ncc", "nhap_hang"]):
            target_domain = "purchase"
        elif any(k in q_clean for k in ["nhan_vien", "tho", "nguoi_ban", "nv"]):
            target_domain = "staff"
        elif any(k in q_clean for k in ["cong_no", "con_no", "so_no", "tra_gop", "con_phai_thu"]):
            target_domain = "debt"
        elif any(k in q_clean for k in ["het_han", "han_dung", "hsd", "can_date", "lo_hang", "ton_kho"]):
            target_domain = "inventory"
        elif any(k in q_clean for k in ["ban", "doanh_thu", "don_hang", "hoa_don", "dthu", "khach"]):
            target_domain = "sales"

        # 2. Score tables with domain contrastive weighting
        scored_tables = []
        for tbl_name, prof in self.table_profiles.items():
            base_score = compute_bm25_score(q_tokens, prof["tokens"])
            
            # Contrastive boost / penalty
            if target_domain and prof["domain"] == target_domain:
                base_score *= 2.5
            elif target_domain == "purchase" and prof["domain"] == "sales":
                base_score *= 0.1  # Strongly suppress sales tables when question asks about purchase!
            elif target_domain == "sales" and prof["domain"] == "purchase":
                base_score *= 0.2  # Strongly suppress purchase tables when question asks about sales!

            # Universal core sales table always has minimum baseline relevance
            if tbl_name == "sales":
                base_score = max(base_score, 1.0 if target_domain != "purchase" else 0.1)

            scored_tables.append((tbl_name, base_score))

        scored_tables.sort(key=lambda x: x[1], reverse=True)
        selected_tables = [tbl for tbl, sc in scored_tables[:top_k_tables] if sc > 0 or tbl == "sales"]
        if not selected_tables and "sales" in self.ws.tables:
            selected_tables = ["sales"]

        # 3. For each selected table, rank columns
        relevant_schema: Dict[str, List[str]] = {}
        for tbl in selected_tables:
            prof = self.table_profiles.get(tbl, {})
            cols = prof.get("columns", [])
            col_tokens = prof.get("col_tokens", {})
            
            scored_cols = []
            for c in cols:
                c_score = compute_bm25_score(q_tokens, col_tokens.get(c, []))
                # Boost key date, id, and amount columns
                if any(k in c.lower() for k in ["ngay", "date", "id", "ma", "tien", "amount", "gia", "sl", "qty"]):
                    c_score += 0.5
                scored_cols.append((c, c_score))
                
            scored_cols.sort(key=lambda x: x[1], reverse=True)
            relevant_schema[tbl] = [c for c, _ in scored_cols[:12]]

        return relevant_schema

    def resolve_entity_column(self, table_name: str, entity_type: str) -> Optional[str]:
        """Maps semantic entity type (customer, staff, supplier, product) to physical column."""
        if table_name not in self.ws.tables:
            return None
        cols = self.ws.tables[table_name].columns
        if entity_type == "customer":
            return next((c for c in cols if any(k in c.lower() for k in ["tengoi", "ten_khach", "khach_hang", "khach", "_customer"])), None)
        elif entity_type == "staff":
            return next((c for c in cols if any(k in c.lower() for k in ["tengoi", "ten_nv", "ho_ten", "tho", "nhan_vien"])), None)
        elif entity_type == "supplier":
            return next((c for c in cols if any(k in c.lower() for k in ["tengoi", "ten_ncc", "nha_cung_cap", "ncc"])), None)
        elif entity_type == "product":
            return next((c for c in cols if any(k in c.lower() for k in ["tengoi", "ten_hang", "ten_sp", "san_pham", "_product"])), None)
        return None
