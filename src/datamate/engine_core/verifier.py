"""
Dual-Paradigm Consistency (DPC) & Verification Engine
======================================================
Inspired by DPC (ACL 2026):
Cross-checks Declarative (DuckDB SQL) and Imperative (Pandas Vectorized)
execution pathways to eliminate shared hallucinations and ensure mathematical
exactness without requiring multi-candidate LLM sampling.

Includes:
1. Declarative <-> Imperative Execution Cross-Checking (DPC).
2. Boundary & Feasibility Sanity Checks (non-negative revenue, valid percentages, date formatting).
3. Risk-Aware Confidence Calibration.
"""

import math
from typing import Any, Tuple, Optional, Dict
import pandas as pd
from datamate.engine_core.ingestion import BusinessWorkspace

class DPCVerifier:
    """
    Dual-Paradigm Consistency Verifier & Sanity Guard.
    """
    def __init__(self, ws: BusinessWorkspace):
        self.ws = ws

    def verify_numerical(
        self,
        sql_val: Any,
        pandas_func,
        confidence: float,
        reason: Optional[str] = None
    ) -> Tuple[Any, float, bool, Optional[str]]:
        """
        DPC Cross-Check for numerical calculations (Revenue, Counts, Quantities).
        Executes pandas_func() independently and compares against sql_val.
        """
        if sql_val is None:
            return None, 0.0, False, "SQL result is NULL"

        try:
            pd_val = pandas_func()
            if pd_val is None:
                return sql_val, confidence, False, reason

            # Convert to numeric float for robust comparison
            s_num = float(sql_val)
            p_num = float(pd_val)

            # Competition numbers are checked to the unit; never hide a real
            # arithmetic disagreement behind a generous relative tolerance.
            is_consistent = math.isclose(s_num, p_num, rel_tol=1e-9, abs_tol=1e-6)
            if is_consistent:
                boosted_conf = min(0.99, max(confidence, 0.98))
                return sql_val, boosted_conf, True, f"{reason or 'Computed'} [DPC Verified: SQL == Pandas ({sql_val})]"
            else:
                # DPC Divergence detected: Declarative and Imperative logic disagree!
                # Demote confidence below threshold to trigger safe Abstain (0 points instead of -1 penalty)
                diff = abs(s_num - p_num)
                demoted_conf = 0.60
                return sql_val, demoted_conf, False, f"DPC Divergence: SQL={s_num} vs Pandas={p_num} (diff={diff:.2f})"
        except Exception as e:
            # If pandas verification fails to execute, retain SQL result with original confidence
            return sql_val, confidence, False, reason

    def sanity_check(
        self,
        answer_type: str,
        val: Any,
        confidence: float,
        question_text: str = ""
    ) -> Tuple[str, Any, float, Optional[str]]:
        """
        Performs boundary, domain-validity, and physical constraints checks.
        """
        q_lower = question_text.lower()

        # `unanswerable` intentionally carries no value.
        if answer_type == "unanswerable":
            return "unanswerable", None, confidence, None

        # 1. Null / Empty Checks
        if val is None or (isinstance(val, float) and math.isnan(val)):
            return "abstain", None, 0.0, "Result value is Null/NaN"

        # 2. Number sanity
        if answer_type == "number":
            if not isinstance(val, (int, float)):
                try:
                    val = float(val)
                except Exception:
                    return "abstain", None, 0.0, f"Cannot convert {val} to number"

            # Check non-negative constraint for standard revenue and counts
            if val < 0:
                is_net_query = any(k in q_lower for k in ["tru", "trừ", "chenh_lech", "chênh lệch", "giam", "giảm", "lai_rong", "lãi ròng", "loi_nhuan", "lợi nhuận"])
                if not is_net_query:
                    return "abstain", None, 0.0, f"Negative value ({val}) for non-differential metric"

            # Check reasonable ceiling (e.g. small SME transaction count should not exceed 100,000,000)
            if any(k in q_lower for k in ["bao_nhieu_don", "may_don", "so_don", "may_khach", "bao_nhieu_khach"]):
                if val > 10_000_000:
                    return "abstain", None, 0.0, f"Order/Customer count {val} suspiciously exceeds SME bounds"

        # 3. Percent sanity
        elif answer_type == "percent":
            if not isinstance(val, (int, float)):
                try:
                    val = float(val)
                except Exception:
                    return "abstain", None, 0.0, f"Cannot convert {val} to percent"

            # Cancellation rate must be between 0% and 100%
            if any(k in q_lower for k in ["ti_le_huy", "tỷ lệ hủy", "tỉ lệ huỷ", "don_huy"]):
                if val < 0.0 or val > 100.0:
                    return "abstain", None, 0.0, f"Cancellation rate {val}% outside valid [0, 100] bound"

        # 4. List sanity
        elif answer_type == "list":
            if not isinstance(val, (list, tuple)):
                return "abstain", None, 0.0, f"Expected list but got {type(val)}"
            # Empty list is a valid filtered result.

        # 5. Date sanity
        elif answer_type == "date":
            s_date = str(val).strip()
            # ISO format: YYYY-MM-DD or YYYY-MM
            import re
            if not re.match(r"^\d{4}-\d{2}(?:-\d{2})?$", s_date):
                return "abstain", None, 0.0, f"Invalid date format: {s_date}"

        return answer_type, val, confidence, None
