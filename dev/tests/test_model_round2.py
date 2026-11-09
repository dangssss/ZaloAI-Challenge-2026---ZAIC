import sys
sys.path.insert(0, 'D:/THIZALO')
import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

model_path = 'D:/THIZALO/app/models/qwen_lora'
print('Loading model...')
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
base_model = AutoModelForCausalLM.from_pretrained(
    'Qwen/Qwen2.5-1.5B-Instruct',
    device_map='auto',
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True
)
model = PeftModel.from_pretrained(base_model, model_path)
model.eval()

system_msg = 'Bạn là chuyên gia phân tích dữ liệu DataMate. Phân tích câu hỏi tiếng Việt của doanh nghiệp SME và sinh Typed Query Plan chuẩn JSON để DuckDB thực thi.'
user_msg = 'Doanh nghiệp: biz_128\nNgày tham chiếu (as_of_date): 2026-09-07\nCác bảng liên quan: [\'sales\', \'danhsachnhaphang\']\nSchema liên quan: {"danhsachnhaphang": ["ma_nhap_hang", "thoi_gian", "can_tra_ncc"]}\nCâu hỏi: tháng này tổng giá trị các phiếu nhập hàng là bao nhiu'

msgs = [
    {'role': 'system', 'content': system_msg},
    {'role': 'user', 'content': user_msg}
]
text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
inputs = tokenizer([text], return_tensors='pt').to(model.device)
with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=100, do_sample=False)
ans = tokenizer.decode(out[0][len(inputs.input_ids[0]):], skip_special_tokens=True)
print('--- MODEL OUTPUT ---')
print(ans)
