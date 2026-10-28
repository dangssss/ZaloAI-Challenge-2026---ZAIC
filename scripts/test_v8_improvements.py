import sys
import os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding='utf-8')
import json
from app.ingestion import get_workspace
from app.planner import SemanticPlanner

planner = SemanticPlanner()

test_cases = [
    {
        "biz": "biz_107",
        "q": "Trong quý 3 năm 2025, doanh thu của cửa hàng được bao nhiêu tiền ạ?",
        "gt": 417375400,
        "type": "number",
        "as_of": "2026-10-28"
    },
    {
        "biz": "biz_107",
        "q": "Cho tôi biết doanh thu tháng 3/2025.",
        "gt": 133482500,
        "type": "number",
        "as_of": "2026-10-28"
    },
    {
        "biz": "biz_107",
        "q": "coi giùm trong tháng 7 năm 2025 cuwar hàng bán đươc mấy kg nếp cái hoa vàng",
        "gt": 34,
        "type": "number",
        "as_of": "2026-10-28"
    },
    {
        "biz": "biz_125",
        "q": "Tháng 11/2025 cửa hàng bán được tổng cộng bao nhiêu tiền nhỉ?",
        "gt": 688156000,
        "type": "number",
        "as_of": "2026-10-28"
    },
    {
        "biz": "biz_109",
        "q": "Tháng 1/2026 nhân viên mã NV003 bán được bao nhiêu tiền?",
        "gt": 95549800,
        "type": "number",
        "as_of": "2026-08-05"
    },
    {
        "biz": "biz_109",
        "q": "Tháng 5/2026 riêng ca sáng bán được tổng cộng bao nhiêu tiền vậy?",
        "gt": 114807200,
        "type": "number",
        "as_of": "2026-08-05"
    },
    {
        "biz": "biz_109",
        "q": "Đếm số đơn bán trong ca sáng tháng 9/2025.",
        "gt": 638,
        "type": "number",
        "as_of": "2026-08-05"
    },
    {
        "biz": "biz_109",
        "q": "dthu các đơn bán qua ddieenj thoại tháng 1/2025 bằng bnhiu % tổng doanh thu tháng 1/2025",
        "gt": 5.27,
        "type": "percent",
        "as_of": "2026-08-05"
    },
    {
        "biz": "biz_124",
        "q": "Tháng 2/2026 nhân viên mã NV001 bán được bao nhiêu tiền?",
        "gt": 109008900,
        "type": "number",
        "as_of": "2026-05-25"
    },
    {
        "biz": "biz_124",
        "q": "trong tháng 2/2026, nhân viên nào có doanh thu cao nhất?",
        "gt": "NV003",
        "type": "string",
        "as_of": "2026-05-25"
    },
    {
        "biz": "biz_108",
        "q": "nhân viên bán giỏi nhất tháng 12/2025 là ai?",
        "gt": "NV001",
        "type": "string",
        "as_of": "2026-10-28"
    },
    {
        "biz": "biz_123",
        "q": "ai là người bán có doanh thu cao nhaats tháng 1 năm 2025",
        "gt": "NV002",
        "type": "string",
        "as_of": "2026-10-28"
    },
    {
        "biz": "biz_130",
        "q": "trong thang 12 nam 2025, so ngay co dthu ≥ 44.000.000 dong la bao nhieu",
        "gt": 15,
        "type": "number",
        "as_of": "2026-10-28"
    },
    {
        "biz": "biz_112",
        "q": "thang 7/2026 co bao nhiu don co dthu tu 55.000 dong tro len",
        "gt": 2345,
        "type": "number",
        "as_of": "2026-10-28"
    }
]

print(f"=== TESTING {len(test_cases)} TARGETED V8 TEST CASES ===")
passed = 0
last_biz = None
ws = None

for i, tc in enumerate(test_cases, 1):
    biz = tc["biz"]
    if biz != last_biz:
        ws = get_workspace(biz, is_test=False)
        last_biz = biz
        
    typ, ans, conf, reason = planner.plan_and_execute(tc["q"], tc["as_of"], ws)
    gt = tc["gt"]
    
    # tolerance for percent (0.1) and large numbers (0.5%)
    is_ok = False
    if tc["type"] == "percent":
        is_ok = (ans is not None and abs(float(ans) - float(gt)) <= 0.1)
    elif tc["type"] == "number" and isinstance(gt, (int, float)):
        if ans is not None:
            diff = abs(float(ans) - float(gt))
            is_ok = (diff == 0 or diff / max(abs(float(gt)), 1) < 0.005)
    else:
        is_ok = (str(ans).strip().lower() == str(gt).strip().lower())
    
    status = "PASS" if is_ok else "FAIL"
    if is_ok:
        passed += 1
    print(f"[{i:02d}] [{status}] [{tc['biz']}] {tc['q'][:50]}...")
    print(f"     Pred: {ans} ({typ}) | GT: {gt} ({tc['type']}) | reason: {reason}")

print(f"\nFinal Result: {passed}/{len(test_cases)} PASS ({passed/len(test_cases):.1%})")
