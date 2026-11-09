import json

notebook = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# 🚀 DataMate 2.0 / VERA-SQL Lite: Qwen2.5-1.5B Fine-Tuning Round 2\n",
    "### 🎯 Mục tiêu Vòng 2: Huấn luyện mô hình Text-to-Structured-Query-Plan (Semantic Planning & Schema Linking)\n",
    "- **Mô hình Base:** `Qwen/Qwen2.5-1.5B-Instruct`\n",
    "- **Dữ liệu huấn luyện:** `sft_round2_plan_dataset.jsonl` (3.000 mẫu Typed Query Plan)\n",
    "- **Thời gian chạy:** ~7 - 10 phút trên GPU T4 miễn phí của Google Colab.\n",
    "- **Nguyên tắc cốt lõi:** LLM hiểu câu hỏi tiếng Việt và ánh xạ cấu trúc bảng/thời gian; DuckDB tính toán số học trên dữ liệu thật ➜ **Không lo ngọng ở Private Test do học vẹt số!**"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# 1. Gỡ bỏ torchvision (loại bỏ triệt để lỗi xung đột C++ operator torchvision::nms) và cài đặt các thư viện NLP\n",
    "!pip uninstall -y torchvision torchtext\n",
    "!pip install -q transformers peft trl datasets accelerate bitsandbytes"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# 2. Kiểm tra GPU\n",
    "import torch\n",
    "if torch.cuda.is_available():\n",
    "    gpu_name = torch.cuda.get_device_name(0)\n",
    "    vram = torch.cuda.get_device_properties(0).total_memory / 1e9\n",
    "    print(f\"✅ Đang chạy trên GPU: {gpu_name} ({vram:.2f} GB VRAM)\")\n",
    "else:\n",
    "    print(\"❌ Chưa bật GPU! Hãy vào menu Runtime -> Change runtime type -> Chọn T4 GPU\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# 3. Tải lên file sft_round2_plan_dataset.jsonl (Nếu chưa có trong thư mục Colab)\n",
    "import os\n",
    "if not os.path.exists('sft_round2_plan_dataset.jsonl'):\n",
    "    print(\"Hãy tải file 'sft_round2_plan_dataset.jsonl' lên Colab:\")\n",
    "    from google.colab import files\n",
    "    uploaded = files.upload()\n",
    "else:\n",
    "    print(\"✅ Đã tìm thấy file 'sft_round2_plan_dataset.jsonl'!\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# 4. Tiến hành Fine-Tuning Qwen2.5-1.5B (LoRA Rank 16, Alpha 32)\n",
    "import json\n",
    "import time\n",
    "import torch\n",
    "from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForSeq2Seq\n",
    "from peft import LoraConfig, get_peft_model, TaskType\n",
    "from datasets import Dataset\n",
    "\n",
    "BASE_MODEL = \"Qwen/Qwen2.5-1.5B-Instruct\"\n",
    "DATASET_PATH = \"sft_round2_plan_dataset.jsonl\"\n",
    "OUTPUT_DIR = \"qwen_lora_round2\"\n",
    "MAX_LEN = 768\n",
    "\n",
    "print(f\"[1/4] Loading Tokenizer & Model: {BASE_MODEL}...\")\n",
    "tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)\n",
    "if tokenizer.pad_token is None:\n",
    "    tokenizer.pad_token = tokenizer.eos_token\n",
    "\n",
    "model = AutoModelForCausalLM.from_pretrained(\n",
    "    BASE_MODEL,\n",
    "    torch_dtype=torch.float16,\n",
    "    device_map=\"auto\",\n",
    "    trust_remote_code=True\n",
    ")\n",
    "if hasattr(model, \"enable_input_require_grads\"):\n",
    "    model.enable_input_require_grads()\n",
    "\n",
    "print(\"[2/4] Applying LoRA Adapter (r=16, alpha=32)...\")\n",
    "peft_config = LoraConfig(\n",
    "    r=16,\n",
    "    lora_alpha=32,\n",
    "    lora_dropout=0.05,\n",
    "    bias=\"none\",\n",
    "    task_type=TaskType.CAUSAL_LM,\n",
    "    target_modules=[\"q_proj\", \"k_proj\", \"v_proj\", \"o_proj\", \"gate_proj\", \"up_proj\", \"down_proj\"]\n",
    ")\n",
    "model = get_peft_model(model, peft_config)\n",
    "model.print_trainable_parameters()\n",
    "\n",
    "print(\"[3/4] Preparing Dataset with Assistant-only Loss Masking...\")\n",
    "records = [json.loads(line) for line in open(DATASET_PATH, encoding='utf-8') if line.strip()]\n",
    "\n",
    "def preprocess(sample):\n",
    "    msgs = sample[\"messages\"]\n",
    "    prompt_text = tokenizer.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)\n",
    "    full_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)\n",
    "    p_ids = tokenizer.encode(prompt_text, add_special_tokens=False)\n",
    "    f_ids = tokenizer.encode(full_text, add_special_tokens=False)[:MAX_LEN]\n",
    "    labels = list(f_ids)\n",
    "    for i in range(min(len(p_ids), len(labels))):\n",
    "        labels[i] = -100\n",
    "    return {\"input_ids\": f_ids, \"attention_mask\": [1] * len(f_ids), \"labels\": labels}\n",
    "\n",
    "tokenized_ds = Dataset.from_list(records).map(preprocess, remove_columns=[\"messages\"])\n",
    "\n",
    "print(\"[4/4] Starting Training...\")\n",
    "training_args = TrainingArguments(\n",
    "    output_dir=OUTPUT_DIR,\n",
    "    num_train_epochs=2,\n",
    "    per_device_train_batch_size=4,\n",
    "    gradient_accumulation_steps=4,\n",
    "    learning_rate=2e-4,\n",
    "    lr_scheduler_type=\"cosine\",\n",
    "    warmup_steps=20,\n",
    "    logging_steps=20,\n",
    "    save_strategy=\"epoch\",\n",
    "    gradient_checkpointing=True,\n",
    "    fp16=True,\n",
    "    report_to=\"none\"\n",
    ")\n",
    "\n",
    "trainer = Trainer(\n",
    "    model=model,\n",
    "    args=training_args,\n",
    "    train_dataset=tokenized_ds,\n",
    "    data_collator=DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8, return_tensors=\"pt\", padding=True)\n",
    ")\n",
    "t0 = time.time()\n",
    "trainer.train()\n",
    "print(f\"✅ Training hoàn tất trong {(time.time() - t0)/60:.2f} phút!\")\n",
    "\n",
    "# Lưu checkpoint\n",
    "trainer.model.save_pretrained(OUTPUT_DIR)\n",
    "tokenizer.save_pretrained(OUTPUT_DIR)\n",
    "print(f\"Đã lưu model vào thư mục: {OUTPUT_DIR}\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# 5. Kiểm thử suy luận nhanh 1 câu hỏi mẫu\n",
    "sample_prompt = [\n",
    "    {\"role\": \"system\", \"content\": \"Bạn là chuyên gia phân tích dữ liệu DataMate. Phân tích câu hỏi tiếng Việt của doanh nghiệp SME và sinh Typed Query Plan chuẩn JSON để DuckDB thực thi.\"},\n",
    "    {\"role\": \"user\", \"content\": \"Doanh nghiệp: biz_128\\nNgày tham chiếu (as_of_date): 2026-09-07\\nCác bảng liên quan: ['sales', 'danhsachnhaphang']\\nSchema liên quan: {\\\"danhsachnhaphang\\\": [\\\"ma_nhap_hang\\\", \\\"thoi_gian\\\", \\\"can_tra_ncc\\\"]}\\nCâu hỏi: tháng này tổng giá trị các phiếu nhập hàng là bao nhiu\"}\n",
    "]\n",
    "test_input = tokenizer.apply_chat_template(sample_prompt, tokenize=False, add_generation_prompt=True)\n",
    "inputs = tokenizer([test_input], return_tensors=\"pt\").to(model.device)\n",
    "with torch.no_grad():\n",
    "    outputs = model.generate(**inputs, max_new_tokens=100, do_sample=False)\n",
    "print(\"💡 Model Output Plan:\")\n",
    "print(tokenizer.decode(outputs[0][len(inputs.input_ids[0]):], skip_special_tokens=True))"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# 6. Tự động nén và tải về file qwen_lora_round2.zip\n",
    "!zip -r qwen_lora_round2.zip qwen_lora_round2\n",
    "from google.colab import files\n",
    "print(\"Đang tải file qwen_lora_round2.zip về máy...\")\n",
    "files.download('qwen_lora_round2.zip')\n",
    "print(\"Sau khi tải về, hãy giải nén toàn bộ các file trong zip vào thư mục: d:\\\\THIZALO\\\\app\\\\models\\\\qwen_lora\")"
   ]
  }
 ],
 "metadata": {
  "accelerator": "GPU",
  "colab": {
   "gpuType": "T4",
   "provenance": []
  },
  "language_info": {
   "name": "python"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 0
}

with open('upload_for_training/Train_Qwen_Round2_TextToPlan.ipynb', 'w', encoding='utf-8') as f:
    json.dump(notebook, f, ensure_ascii=False, indent=2)

print("Created upload_for_training/Train_Qwen_Round2_TextToPlan.ipynb successfully!")
