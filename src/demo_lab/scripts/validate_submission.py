"""Rulebook §9 Strict Submission Validator.

Validates any submission.jsonl against the official competition rules:
1. Valid JSON per line.
2. Every row must contain "id" and "type".
3. Valid type in {number, percent, date, boolean, string, list, table, unanswerable, abstain}.
4. Strict type formatting checks:
   - number: JSON number (not quoted string, no comma, no unit suffix, no NaN/Inf).
   - percent: numeric float (e.g. 12.4, NO '%' character).
   - date: ISO format 'YYYY-MM-DD' or 'YYYY-MM'.
   - boolean: true/false JSON boolean (NO string 'có'/'không', NO 1/0).
   - string: non-empty string.
   - list: JSON array [...].
   - table: dict with 'columns' and 'rows'.
   - unanswerable: optional 'reason' must be string.
5. Duplicate ID detection and missing question ID check against ground truth.

Usage:
    PYTHONPATH=src python -m demo_lab.scripts.validate_submission --submission result/submission.jsonl
    PYTHONPATH=src python -m demo_lab.scripts.validate_submission --submission result/submission.jsonl --questions train/questions.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

VALID_TYPES = {
    "number", "percent", "date", "boolean", "string", "list", "table", "unanswerable", "abstain"
}


def validate_submission_file(sub_path: Path, q_path: Path | None = None) -> bool:
    print(f"=== Validating Submission File: {sub_path} ===\n")
    if not sub_path.exists():
        print(f"[FAIL] Submission file does not exist: {sub_path}")
        return False

    lines = sub_path.read_text(encoding="utf-8").splitlines()
    if not lines:
        print("[FAIL] Submission file is empty!")
        return False

    errors: list[str] = []
    warnings: list[str] = []
    seen_ids: set[str] = set()
    type_counts: dict[str, int] = {t: 0 for t in VALID_TYPES}
    type_counts["invalid"] = 0

    for line_idx, line in enumerate(lines, 1):
        line = line.strip()
        if not line:
            warnings.append(f"Line {line_idx}: empty line")
            continue

        try:
            row = json.loads(line)
        except Exception as e:
            errors.append(f"Line {line_idx}: Invalid JSON syntax - {e}")
            continue

        if not isinstance(row, dict):
            errors.append(f"Line {line_idx}: Row is not a JSON object")
            continue

        # Check required fields
        qid = row.get("id")
        ans_type = row.get("type")

        if not qid or not isinstance(qid, str):
            errors.append(f"Line {line_idx}: Missing or invalid 'id'")
            continue

        if qid in seen_ids:
            errors.append(f"Line {line_idx} (id '{qid}'): Duplicate question id detected!")
        seen_ids.add(qid)

        if ans_type not in VALID_TYPES:
            errors.append(f"Line {line_idx} (id '{qid}'): Invalid type '{ans_type}'. Allowed: {sorted(VALID_TYPES)}")
            type_counts["invalid"] += 1
            continue

        type_counts[ans_type] += 1
        ans_val = row.get("answer")

        # Type-specific validation
        if ans_type == "number":
            if ans_val is None or type(ans_val) not in (int, float) or isinstance(ans_val, bool):
                errors.append(f"Line {line_idx} (id '{qid}'): 'number' must be int or float, got {type(ans_val).__name__} ({ans_val})")
            elif not math.isfinite(ans_val):
                errors.append(f"Line {line_idx} (id '{qid}'): 'number' cannot be NaN or Infinity")

        elif ans_type == "percent":
            if ans_val is None or type(ans_val) not in (int, float) or isinstance(ans_val, bool):
                errors.append(f"Line {line_idx} (id '{qid}'): 'percent' must be numeric float, got {type(ans_val).__name__} ({ans_val})")
            elif not math.isfinite(ans_val):
                errors.append(f"Line {line_idx} (id '{qid}'): 'percent' cannot be NaN or Infinity")
            elif isinstance(ans_val, str) and "%" in ans_val:
                errors.append(f"Line {line_idx} (id '{qid}'): 'percent' contains '%' symbol - forbidden in Rulebook §9")

        elif ans_type == "date":
            if not isinstance(ans_val, str):
                errors.append(f"Line {line_idx} (id '{qid}'): 'date' must be a string, got {type(ans_val).__name__}")
            elif not re.fullmatch(r"\d{4}-\d{2}(?:-\d{2})?", ans_val):
                errors.append(f"Line {line_idx} (id '{qid}'): 'date' must follow YYYY-MM-DD or YYYY-MM, got '{ans_val}'")

        elif ans_type == "boolean":
            if not isinstance(ans_val, bool):
                errors.append(f"Line {line_idx} (id '{qid}'): 'boolean' must be true/false, got {type(ans_val).__name__} ('{ans_val}')")

        elif ans_type == "string":
            if not isinstance(ans_val, str):
                errors.append(f"Line {line_idx} (id '{qid}'): 'string' must be a string, got {type(ans_val).__name__}")
            elif not ans_val.strip():
                warnings.append(f"Line {line_idx} (id '{qid}'): 'string' answer is whitespace only")

        elif ans_type == "list":
            if not isinstance(ans_val, list):
                errors.append(f"Line {line_idx} (id '{qid}'): 'list' must be a JSON array [...], got {type(ans_val).__name__}")
            elif len(ans_val) == 0:
                warnings.append(f"Line {line_idx} (id '{qid}'): 'list' is empty")

        elif ans_type == "table":
            if not isinstance(ans_val, dict):
                errors.append(f"Line {line_idx} (id '{qid}'): 'table' must be a JSON dict, got {type(ans_val).__name__}")
            else:
                cols = ans_val.get("columns")
                rows = ans_val.get("rows")
                if not isinstance(cols, list) or not isinstance(rows, list):
                    errors.append(f"Line {line_idx} (id '{qid}'): 'table' must contain 'columns' and 'rows' lists")
                elif not all(isinstance(c, str) for c in cols):
                    errors.append(f"Line {line_idx} (id '{qid}'): 'table' column headers must be strings")

        elif ans_type == "unanswerable":
            reason = row.get("reason")
            if reason is not None and not isinstance(reason, str):
                errors.append(f"Line {line_idx} (id '{qid}'): 'reason' for unanswerable must be a string")

    # If questions.jsonl was provided, check for completeness
    if q_path and q_path.exists():
        expected_ids = {
            json.loads(line)["id"] for line in q_path.read_text(encoding="utf-8").splitlines() if line.strip()
        }
        missing = expected_ids - seen_ids
        extra = seen_ids - expected_ids
        if missing:
            errors.append(f"Missing {len(missing)} question IDs from questions.jsonl! Example: {list(missing)[:5]}")
        if extra:
            warnings.append(f"Found {len(extra)} IDs not present in questions.jsonl. Example: {list(extra)[:5]}")

    # Summary Output
    print("--- Distribution of Answer Types ---")
    total_valid = sum(type_counts[t] for t in VALID_TYPES)
    for t in sorted(VALID_TYPES):
        cnt = type_counts[t]
        pct = (cnt / total_valid * 100) if total_valid else 0.0
        print(f"  {t:<14}: {cnt:>5} ({pct:>5.1f}%)")

    print("\n--- Validation Verdict ---")
    if warnings:
        print(f"[!] {len(warnings)} Warnings:")
        for w in warnings[:10]:
            print(f"    - {w}")
        if len(warnings) > 10:
            print(f"    ... and {len(warnings) - 10} more warnings.")

    if errors:
        print(f"\n[FAIL] Found {len(errors)} FATAL ERRORS:")
        for e in errors[:15]:
            print(f"    [X] {e}")
        if len(errors) > 15:
            print(f"    ... and {len(errors) - 15} more errors.")
        print("\n=> Submission CANNOT be uploaded until these format errors are resolved!")
        return False
    else:
        print("\n[PASS] All format checks passed 100%! Submission adheres strictly to Rulebook §9.")
        return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Strict Submission File Validator (Rulebook §9)")
    parser.add_argument("--submission", type=Path, required=True, help="Path to submission.jsonl file")
    parser.add_argument("--questions", type=Path, default=None, help="Optional questions.jsonl to check completeness")
    opts = parser.parse_args()

    success = validate_submission_file(opts.submission, opts.questions)
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
