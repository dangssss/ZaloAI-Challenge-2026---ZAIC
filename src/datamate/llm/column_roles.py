"""Column roles: what a shop column holds, for the columns the README rules could not place.

A second model job besides the QuerySpec parser (its own LoRA, served by vLLM as
COLUMN_LORA next to the parser's adapter). Given a column's header, the README
description when there is one, its table's other headers and a few of its values, the
model answers one role of ROLES. Every answer is checked on the data before ingestion
uses it (ingest/attributes.py); this module only builds prompts and reads replies.

The teacher label of a described column is read from the organiser description with the
same phrases ingestion uses (`teacher_role`); scripts/column_roles.py builds the data from
train shops, scores the base model (few-shot) and the adapter on held-out shops.
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional

COLUMN_LORA = "columns"  # adapter name on the vLLM server (vllm_wsl.sh)

# role -> what it holds (shown to the model)
ROLES = {
    "order_id": "mã đơn / số hoá đơn / số phiếu bán",
    "status": "trạng thái đơn: hoàn thành, huỷ, trả hàng, đang giao",
    "notes": "ghi chú tự do của đơn",
    "channel": "kênh bán: tại quầy, Zalo, điện thoại, sàn TMĐT, giao hàng",
    "payment_method": "hình thức thanh toán: tiền mặt, chuyển khoản, ví, COD, ghi nợ",
    "customer_group": "nhóm / hạng khách: lẻ, sỉ, thân thiết, VIP",
    "staff": "nhân viên bán / thu ngân / thợ làm",
    "category": "nhóm hàng / loại hàng / danh mục",
    "unit": "đơn vị tính của dòng: cái, hộp, thùng, kg",
    "customer_code": "mã khách",
    "customer_name": "tên khách",
    "product": "tên hàng / món",
    "product_code": "mã hàng / mã vạch / ghi tắt hàng",
    "other": "thứ khác: ngày giờ, tiền, số lượng, địa chỉ, số điện thoại ...",
}

# organiser description -> role, first match wins (the phrases ingestion reads)
TEACHER = (
    ("order_id", r"^mã đơn|^số thứ tự đơn|^số (?:hoá|hóa) đơn|^mã (?:hoá|hóa) đơn"),
    ("status", r"^trạng thái đơn|^trạng thái xử lý|^tình trạng đơn|^tiến độ"),
    ("customer_code", r"^mã khách"),
    ("product_code", r"^mã hàng|ghi tắt"),
    ("customer_name", r"^tên khách|^họ tên khách|^tên người mua"),
    ("product", r"^tên hàng|^tên sản phẩm|^hàng bán|^tên món|^tên$"),
    ("unit", r"^đơn vị (?:tính|bán|cơ bản|lớn|nhập)|^đvt\b"),
    ("channel", r"\bkênh\b"),
    ("payment_method", r"hình thức thanh toán|phương thức thanh toán"),
    ("customer_group", r"nhóm khách|loại khách"),
    ("staff", r"nhân viên|\bthợ\b|người bán|thu ngân"),
    ("category", r"nhóm hàng|loại hàng|danh mục|loại sản phẩm"),
    ("notes", r"^ghi chú"),
)
VALUES_SHOWN = 10


def teacher_role(description: str) -> str:
    text = " ".join(description.strip().lower().split())
    return next((role for role, pattern in TEACHER if re.search(pattern, text)), "other")


SYSTEM = (
    "Bạn đọc một cột trong sổ sách bán hàng của một cửa hàng nhỏ ở Việt Nam và cho biết cột đó chứa gì. "
    "Trả về đúng một JSON {\"role\": \"<vai trò>\"}, vai trò là một trong:\n"
    + "\n".join(f"- {role}: {meaning}" for role, meaning in ROLES.items())
    + "\nDựa vào giá trị của cột trước hết, rồi tên cột và mô tả (nếu có). Không chắc thì trả \"other\"."
)

# few-shot turns for the base model (the adapter is trained without them)
EXAMPLES = (
    ({"table": "BanHang", "header": "Nguồn đơn", "description": "", "other_headers": ["Ngày", "Mã HĐ", "Tổng tiền"],
      "values": ["Tại quầy", "Zalo", "Shopee", "Tại quầy", "Điện thoại"]}, "channel"),
    ({"table": "HoaDon", "header": "Cột 6", "description": "", "other_headers": ["Mã HĐ", "Khách", "Tổng"],
      "values": ["Tiền mặt", "CK", "Momo", "Tiền mặt", "Ghi nợ"]}, "payment_method"),
    ({"table": "SoBan", "header": "Người lập", "description": "", "other_headers": ["Số phiếu", "Ngày", "Hàng"],
      "values": ["Lan", "a Hùng", "Lan", "Minh Thư", "a Hùng"]}, "staff"),
    ({"table": "SoBan", "header": "Cột 3", "description": "", "other_headers": ["Ngày", "Hàng", "SL"],
      "values": ["20/03/2025", "21/03/2025", "21/03/2025"]}, "other"),
    ({"table": "SoBan", "header": "SL", "description": "số lượng", "other_headers": ["Hàng", "ĐVT", "Đơn giá"],
      "values": ["1", "2", "12", "1", "5"]}, "other"),
)


def column_prompt(column: dict[str, Any]) -> str:
    shown = {key: column.get(key) for key in ("table", "header", "description", "other_headers")}
    shown["values"] = list(column.get("values") or [])[:VALUES_SHOWN]
    return json.dumps(shown, ensure_ascii=False)


def messages(column: dict[str, Any], few_shot: bool = False) -> list[dict[str, str]]:
    turns = [{"role": "system", "content": SYSTEM}]
    if few_shot:
        for example, role in EXAMPLES:
            turns += [{"role": "user", "content": column_prompt(example)},
                      {"role": "assistant", "content": json.dumps({"role": role})}]
    return turns + [{"role": "user", "content": column_prompt(column)}]


def reply(role: str) -> str:
    return json.dumps({"role": role})


def ask(url: str, model: str, turns: list[dict[str, str]], timeout: float = 120) -> tuple[str, float]:
    """(reply text, seconds) from an OpenAI-compatible server (vLLM), greedy."""
    import time
    import urllib.request
    body = json.dumps({"model": model, "messages": turns, "temperature": 0, "max_tokens": 20}).encode("utf-8")
    request = urllib.request.Request(f"{url.rstrip('/')}/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        text = json.loads(response.read())["choices"][0]["message"]["content"]
    from datamate.evaluation.question_log import model_call
    model_call(model, text)
    return text, time.perf_counter() - started


def read_role(text: str) -> Optional[str]:
    """The role in a model reply, or None when it names none of ROLES."""
    found = re.search(r"\{.*?\}", text or "", re.S)
    try:
        role = json.loads(found.group(0)).get("role") if found else None
    except (ValueError, AttributeError):
        role = None
    if role is None:
        role = next((r for r in ROLES if re.search(rf"\b{r}\b", text or "")), None)
    return role if role in ROLES else None
