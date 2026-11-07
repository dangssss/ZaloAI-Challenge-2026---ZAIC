import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demo_lab.pipeline import build_pipeline

pipeline = build_pipeline(policy="p0_only")

items = [
    # 1. q_ca29c57994d9 (Was wrong: 1646673 vs exp 290169)
    {"id": "q_ca29c57994d9", "business_id": "biz_106", "question": "den het ngay 30/10/2025, nhung don dat cach do hon 15 ngay ma chua tra het con no tong cong bn", "as_of_date": "2025-10-30", "exp": 290169, "type": "number"},
    # 2. q_3afd914e38c7 (Was abstain)
    {"id": "q_3afd914e38c7", "business_id": "biz_117", "question": "dthu tuan truoc cua cua hang la bnhiu", "as_of_date": "2025-07-06", "exp": 232105100, "type": "number"},
    # 3. q_f7eb4c1dfb74 (Was abstain)
    {"id": "q_f7eb4c1dfb74", "business_id": "biz_117", "question": "tuan nay dthu duoc bao nhiu", "as_of_date": "2025-02-28", "exp": 200921900, "type": "number"},
    # 4. q_426baab167a3 (Was abstain)
    {"id": "q_426baab167a3", "business_id": "biz_106", "question": "Tháng 7/2025, Võ Thảo Khánh ghi nợ thêm bao nhiêu tiền và đã trả nợ được bao nhiêu?", "as_of_date": "2025-08-01", "exp": [78000, 25000], "type": "list"},
    # 5. q_97378cee7c0e (Was abstain)
    {"id": "q_97378cee7c0e", "business_id": "biz_106", "question": "Khách Vũ Cường Quân tháng 9/2025 nợ thêm bao nhiêu, trả được bao nhiêu nhỉ?", "as_of_date": "2025-10-01", "exp": [30000, 10000], "type": "list"},
    # 6. q_501e4b45bd00 (Was abstain)
    {"id": "q_501e4b45bd00", "business_id": "biz_106", "question": "tinh lai gop thang 12/2025", "as_of_date": "2026-09-14", "exp": 215776976, "type": "number"},
    # 7. q_81cc91f86744 (Was abstain)
    {"id": "q_81cc91f86744", "business_id": "biz_106", "question": "xem giúp cho tôi biết lời gộp tháng 9 nawm 2025", "as_of_date": "2026-09-14", "exp": 190133805, "type": "number"},
    # 8. q_4bc3846b6f5b (Was abstain)
    {"id": "q_4bc3846b6f5b", "business_id": "biz_106", "question": "Tháng này, doanh thu từ khách nhóm thân thiết chiếm bao nhiêu phần trăm tổng doanh thu của cửa hàng vậy?", "as_of_date": "2025-10-01", "exp": None, "type": "unanswerable"},
    # 9. q_ecca6bcc3dfc (Was abstain)
    {"id": "q_ecca6bcc3dfc", "business_id": "biz_103", "question": "Đến hết ngày 09/07/2026, số tiền khách còn thiếu là bao nhiêu?", "as_of_date": "2026-07-09", "exp": None, "type": "unanswerable"}
]

print("Running pipeline verification on all 9 targets:\n")
all_passed = True
for it in items:
    pred, tr = pipeline.answer(it)
    val = pred.get("answer")
    ans_t = pred.get("type")
    
    match = (val == it["exp"] and ans_t == it["type"])
    if not match:
        all_passed = False
    status_str = "PASS" if match else "FAIL"
    print(f"[{it['id']}] {status_str}: pred=({ans_t}, {val}) | exp=({it['type']}, {it['exp']})")
    print(f"   Branch: {tr.final_branch} | Reason: {tr.p0_reason}")

print(f"\nFinal Result: {'ALL 9 TARGETS PASSED 100%' if all_passed else 'SOME TARGETS FAILED'}")
