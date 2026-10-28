import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding='utf-8')

from app.ingestion import get_workspace
from app.planner import SemanticPlanner

questions = [json.loads(line) for line in Path('train/questions.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
answers = {a['id']: a for a in [json.loads(line) for line in Path('train/answers.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]}

planner = SemanticPlanner()

search_phrases = [
    # Purchase
    "Mì Omachi sườn hầm nhập vào giá bình quân",
    "giá nhập bình quân một hộp Bánh croissant",
    "Bột giặt OMO 3kg trong tháng 6 năm 2025",
    "giá nhập bình quân một hộp Oresol 245",
    "gia nhap binh quan mot thung bia tiger lon",
    "giá nhập bình quân một hộp Panadol Extra",
    "acemuc kids 200mg hộp 30 gói nhập vào giá bình quân",
    # Proportion
    "doanh thu nhóm hàng mì gói chiếm bao nhiêu phần trăm tổng doanh thu tháng 1 năm 2025",
    "nhóm hải sản chiếm bao nhiêu % doanh thu",
    "nhóm nướng chiếm bao nhiêu % doanh thu",
    "doanh thu nhoms hàng sinh tố chiếm bao nhiêu % tổng doanh thu thangs 9 năm 2025",
    "Tỉ trọng doanh thu các đơn bán qua Zalo OA trong tổng doanh thu tháng này",
    # Debt
    "khach con no cua hang tong cong bao nhieu tinh den het ngay 15/05/2026",
    "Đến hết ngày 23/06/2025, số khách còn công nợ với cửa hàng là bao nhiêu",
    "Xem giúp khách còn nợ cửa hàng tổng cộng bao nhiêu tính đến hết ngày 20/09/2025",
]

target_qs = []
for phrase in search_phrases:
    match = next((q for q in questions if phrase.lower() in q['question'].lower()), None)
    if match:
        target_qs.append(match)
    else:
        print(f"Phrase not found: {phrase}")

target_qs.sort(key=lambda x: x['business_id'])
print(f"Testing {len(target_qs)} targeted questions across all fixed areas...\n")

correct = 0
last_biz = None
ws = None

for q in target_qs:
    biz = q['business_id']
    if biz != last_biz:
        print(f"--- Loading {biz} ---", flush=True)
        ws = get_workspace(biz, is_test=False)
        last_biz = biz
    
    typ, val, conf, reason = planner.plan_and_execute(q['question'], q['as_of_date'], ws)
    gt = answers.get(q['id'], {})
    gt_type = gt.get('type')
    gt_ans = gt.get('answer')
    
    match = (typ == gt_type and (val == gt_ans or (isinstance(val, (int, float)) and isinstance(gt_ans, (int, float)) and abs(val - gt_ans) < 0.05)))
    if match:
        correct += 1
        print(f"✅ PASS [{biz}] {q['question'][:45]}... => Pred: {val} == GT: {gt_ans} ({reason})", flush=True)
    else:
        print(f"❌ FAIL [{biz}] {q['question'][:45]}... => Pred: ({typ}) {val} != GT: ({gt_type}) {gt_ans} ({reason})", flush=True)

print(f"\nFinal Result: {correct}/{len(target_qs)} ({correct/len(target_qs)*100:.1f}%)")
