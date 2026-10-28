import json
import re
import unicodedata
from typing import Dict, Any, List, Tuple, Optional

def normalize_string(s: str) -> str:
    """Normalize string: strip, lowercase, unify whitespace and punctuation."""
    if s is None:
        return ""
    s = str(s).strip()
    s = unicodedata.normalize("NFC", s)
    s = re.sub(r"\s+", " ", s).lower()
    return s

def compare_number(pred: Any, target: Any, is_money: bool = False) -> bool:
    try:
        p = float(pred)
        t = float(target)
        if abs(p - t) < 1e-4:
            return True
        # If integer money or count
        if abs(round(p) - round(t)) == 0 and abs(p - t) < 0.6:
            return True
        return False
    except (ValueError, TypeError):
        return False

def compare_percent(pred: Any, target: Any) -> bool:
    try:
        p = round(float(pred), 2)
        t = round(float(target), 2)
        return abs(p - t) <= 0.01
    except (ValueError, TypeError):
        return False

def compare_date(pred: Any, target: Any) -> bool:
    if pred is None or target is None:
        return False
    return str(pred).strip() == str(target).strip()

def compare_boolean(pred: Any, target: Any) -> bool:
    if isinstance(pred, str):
        if pred.lower() == "true":
            pred = True
        elif pred.lower() == "false":
            pred = False
    return bool(pred) == bool(target)

def compare_string(pred: Any, target: Any, aliases: Optional[List[str]] = None) -> bool:
    p_norm = normalize_string(pred)
    t_norm = normalize_string(target)
    if p_norm == t_norm:
        return True
    if aliases:
        for a in aliases:
            if isinstance(a, list):
                for sub_a in a:
                    if p_norm == normalize_string(sub_a):
                        return True
            elif p_norm == normalize_string(a):
                return True
    return False

def compare_list(pred: Any, target: Any, aliases: Optional[List[Any]] = None) -> bool:
    if not isinstance(pred, list) or not isinstance(target, list):
        return False
    if len(pred) != len(target):
        return False
    for i in range(len(target)):
        p_val = pred[i]
        t_val = target[i]
        alias_val = aliases[i] if (aliases and i < len(aliases)) else None
        
        # Determine comparison type by target element
        if isinstance(t_val, (int, float)):
            if not compare_number(p_val, t_val):
                return False
        elif isinstance(t_val, str):
            if not compare_string(p_val, t_val, aliases=alias_val):
                return False
        else:
            if p_val != t_val:
                return False
    return True

def compare_table(pred: Any, target: Any, aliases: Optional[List[Any]] = None) -> bool:
    if not isinstance(pred, dict) or not isinstance(target, dict):
        return False
    pred_rows = pred.get("rows", [])
    tgt_rows = target.get("rows", [])
    if len(pred_rows) != len(tgt_rows):
        return False
    
    # Check matching rows (unordered)
    matched = [False] * len(tgt_rows)
    for p_row in pred_rows:
        found = False
        for j, t_row in enumerate(tgt_rows):
            if matched[j]:
                continue
            if len(p_row) != len(t_row):
                continue
            # match row elements
            row_match = True
            for k in range(len(t_row)):
                pv = p_row[k]
                tv = t_row[k]
                if isinstance(tv, (int, float)):
                    if not compare_number(pv, tv):
                        row_match = False
                        break
                elif isinstance(tv, str):
                    if not compare_string(pv, tv):
                        row_match = False
                        break
                else:
                    if pv != tv:
                        row_match = False
                        break
            if row_match:
                matched[j] = True
                found = True
                break
        if not found:
            return False
    return True

def evaluate_single_answer(pred: Dict[str, Any], ground_truth: Dict[str, Any]) -> Tuple[int, str]:
    """
    Returns (score, status):
    score: +1 (Correct), -1 (Incorrect), 0 (Abstain)
    status: 'correct', 'incorrect', 'abstain'
    """
    pred_type = pred.get("type")
    gt_type = ground_truth.get("type")
    
    if pred_type == "abstain":
        return 0, "abstain"
    
    if pred_type == "unanswerable":
        if gt_type == "unanswerable":
            return 1, "correct"
        else:
            return -1, "incorrect"
            
    if gt_type == "unanswerable":
        return -1, "incorrect"
        
    if pred_type != gt_type:
        # Check if type conversion is possible (e.g. number vs percent)
        if gt_type == "percent" and pred_type == "number":
            # allowed if format matches number
            pass
        else:
            return -1, "incorrect"
            
    pred_ans = pred.get("answer")
    gt_ans = ground_truth.get("answer")
    aliases = ground_truth.get("alias", [])
    
    is_correct = False
    if gt_type == "number":
        is_correct = compare_number(pred_ans, gt_ans)
    elif gt_type == "percent":
        is_correct = compare_percent(pred_ans, gt_ans)
    elif gt_type == "date":
        is_correct = compare_date(pred_ans, gt_ans)
    elif gt_type == "boolean":
        is_correct = compare_boolean(pred_ans, gt_ans)
    elif gt_type == "string":
        is_correct = compare_string(pred_ans, gt_ans, aliases)
    elif gt_type == "list":
        is_correct = compare_list(pred_ans, gt_ans, aliases)
    elif gt_type == "table":
        is_correct = compare_table(pred_ans, gt_ans, aliases)
    else:
        is_correct = (pred_ans == gt_ans)
        
    if is_correct:
        return 1, "correct"
    return -1, "incorrect"

def compute_pa_metrics(predictions: List[Dict[str, Any]], ground_truths: List[Dict[str, Any]]) -> Dict[str, Any]:
    gt_map = {item["id"]: item for item in ground_truths}
    total = len(ground_truths)
    correct = 0
    incorrect = 0
    abstain = 0
    
    details_by_type = {}
    
    for pred in predictions:
        qid = pred.get("id")
        if qid not in gt_map:
            continue
        gt = gt_map[qid]
        score, status = evaluate_single_answer(pred, gt)
        
        t = gt.get("type", "unknown")
        if t not in details_by_type:
            details_by_type[t] = {"total": 0, "correct": 0, "incorrect": 0, "abstain": 0}
        details_by_type[t]["total"] += 1
        details_by_type[t][status] += 1
        
        if status == "correct":
            correct += 1
        elif status == "incorrect":
            incorrect += 1
        elif status == "abstain":
            abstain += 1
            
    # Unanswered count (if some questions were completely missing from predictions)
    missing = total - (correct + incorrect + abstain)
    abstain += missing  # missing treated as abstain (0 points)
    
    pa_score = (correct - incorrect) / total if total > 0 else 0.0
    coverage = (correct + incorrect) / total if total > 0 else 0.0
    accuracy = correct / (correct + incorrect) if (correct + incorrect) > 0 else 0.0
    
    return {
        "PA": round(pa_score, 4),
        "Total": total,
        "Correct": correct,
        "Incorrect": incorrect,
        "Abstain": abstain,
        "Coverage": round(coverage, 4),
        "Accuracy": round(accuracy, 4),
        "ByType": details_by_type
    }
