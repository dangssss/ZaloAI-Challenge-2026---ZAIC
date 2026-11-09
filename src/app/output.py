import json
import math
from typing import Any, Dict, Optional, List

class OutputFormatter:
    @staticmethod
    def format(
        question_id: str,
        answer_type: str,
        raw_val: Any,
        reason: Optional[str] = None
    ) -> Dict[str, Any]:
        if answer_type == "abstain":
            return {"id": question_id, "type": "abstain"}
            
        if answer_type == "unanswerable":
            res = {"id": question_id, "type": "unanswerable"}
            if reason:
                res["reason"] = str(reason)
            return res

        if raw_val is None or (isinstance(raw_val, float) and math.isnan(raw_val)):
            return {"id": question_id, "type": "abstain"}

        if answer_type == "number":
            try:
                num = float(raw_val)
                # Money / Count: check if integer
                if abs(num - round(num)) < 1e-4:
                    return {"id": question_id, "type": "number", "answer": int(round(num))}
                return {"id": question_id, "type": "number", "answer": round(num, 2)}
            except (ValueError, TypeError):
                return {"id": question_id, "type": "abstain"}

        elif answer_type == "percent":
            try:
                num = float(raw_val)
                return {"id": question_id, "type": "percent", "answer": round(num, 2)}
            except (ValueError, TypeError):
                return {"id": question_id, "type": "abstain"}

        elif answer_type == "string":
            s = str(raw_val).strip()
            if not s:
                return {"id": question_id, "type": "abstain"}
            return {"id": question_id, "type": "string", "answer": s}

        elif answer_type == "date":
            s = str(raw_val).strip()
            if not s:
                return {"id": question_id, "type": "abstain"}
            return {"id": question_id, "type": "date", "answer": s}

        elif answer_type == "boolean":
            if isinstance(raw_val, str):
                value = raw_val.strip().lower() in {"true", "1", "yes", "co", "có"}
            else:
                value = bool(raw_val)
            return {"id": question_id, "type": "boolean", "answer": value}

        elif answer_type == "list":
            if not isinstance(raw_val, list):
                raw_val = [raw_val]
            # format list elements
            formatted_list = []
            for item in raw_val:
                if isinstance(item, (int, float)):
                    if abs(item - round(item)) < 1e-4:
                        formatted_list.append(int(round(item)))
                    else:
                        formatted_list.append(round(item, 2))
                else:
                    formatted_list.append(str(item).strip())
            return {"id": question_id, "type": "list", "answer": formatted_list}

        elif answer_type == "table":
            if isinstance(raw_val, dict) and "columns" in raw_val and "rows" in raw_val:
                return {"id": question_id, "type": "table", "answer": raw_val}
            return {"id": question_id, "type": "abstain"}

        return {"id": question_id, "type": "abstain"}
