"""Second voice on a ranking whose criterion nothing measures (criterion.py): does the shop record it?

criterion.py flags a ranking ("ai … nhất") whose criterion has no measurable word; alone it
only withholds the answer, since a word it does not know may still name something the shop
writes down ("khách hài lòng nhất" with a satisfaction-score column). This module asks the
base model, without any adapter, one yes / no question by meaning, not by word list: given
the shop's columns as its README describes them, is the criterion recorded? Rulebook §7: what
the files do not record is unanswerable, and is not inferred from another column.

    recorded(question, ws)  ->  True   the shop records it (or one of its columns measures it)
                                False  nothing records it: the ranking is unanswerable
                                None   no server, no reply, or a reply that is neither

The model is the one vLLM already serves for the adapters (DATAMATE_JUDGE_URL,
DATAMATE_JUDGE_MODEL), greedy, a few tokens. Its raw reply goes to the question's log.
"""

from __future__ import annotations

import json
import logging
import os
import urllib.request
from typing import Any, Optional

from datamate.evaluation.question_log import model_call
from datamate.question.normalizer import fold_tokens

logger = logging.getLogger(__name__)

BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
MAX_COLUMNS = 120

SYSTEM_PROMPT = (
    "Bạn kiểm tra câu hỏi xếp hạng của một cửa hàng. Cửa hàng chỉ có các cột dữ liệu được liệt kê. "
    "Hãy xác định tiêu chí xếp hạng (điều được hỏi là \"nhất\") và trả lời: dữ liệu có ghi hoặc tính được "
    "đúng tiêu chí đó không?\n"
    "- Tính được: tiền, số lượng, số đơn, số lần mua, giá, ngày, tỉ lệ huỷ / trả, nợ, tồn kho, lãi, "
    "hoặc một cột có sẵn ghi đúng điều được hỏi.\n"
    "- Không tính được: phẩm chất, tính cách, cảm nhận, thái độ của người hay của hàng mà không cột nào ghi. "
    "Không được suy ra từ cột khác (ví dụ lấy doanh thu hay số lần huỷ đơn thay cho một tính cách).\n"
    "Trả lời hai dòng. Dòng 1: \"Tiêu chí: <điều được hỏi là nhất, kèm cách gọi khác nếu có>\". "
    "Dòng 2: \"CÓ: <cột hoặc phép tính>\" nếu một cột ghi hoặc tính được tiêu chí đó (đọc hết danh sách cột, "
    "kể cả cột cùng nghĩa khác chữ), ngược lại \"KHÔNG\"."
)

# Criteria none of the held-out trait sets use; columns written like a README's or bare headers.
FEW_SHOTS = (
    (["Thành tiền: thành tiền sau giảm", "Khách hàng: tên khách", "Ngày: ngày bán"],
     "Khách nào chi nhiều tiền nhất tháng 3?", "Tiêu chí: số tiền khách chi\nCÓ: tổng Thành tiền theo khách"),
    (["Thành tiền: thành tiền sau giảm", "Khách hàng: tên khách", "Trạng thái: trạng thái đơn"],
     "Khách nào dễ thương nhất năm nay?", "Tiêu chí: dễ thương (tính cách)\nKHÔNG"),
    (["Tên hàng: tên hàng", "Số lượng: số lượng", "Điểm đánh giá: điểm khách chấm cho đơn (1-5)"],
     "Món nào được khách khen nhiều nhất?", "Tiêu chí: được khen (điểm khách đánh giá)\nCÓ: Điểm đánh giá"),
    (["Tên hàng: tên hàng", "Số lượng: số lượng", "Đơn giá: đơn giá"],
     "Món nào được khách khen nhiều nhất?", "Tiêu chí: được khen (điểm khách đánh giá)\nKHÔNG"),
    (["ma_kh", "ten_kh", "thanh_tien", "ma_don", "ngay", "ghi_chu", "ngay_sinh", "sdt"],
     "Khách nào lớn tuổi nhất?", "Tiêu chí: lớn tuổi (tuổi, ngày sinh)\nCÓ: ngay_sinh"),
    (["Nhân viên: người bán", "Thành tiền: thành tiền", "Mã đơn: mã đơn"],
     "Nhân viên nào tận tình nhất tháng này?", "Tiêu chí: tận tình (thái độ phục vụ)\nKHÔNG"),
)


def shop_columns(ws: Any) -> list[str]:
    """The shop's columns as "header: README description", or bare headers without a README. Cached on ws."""
    cached = getattr(ws, "_judge_columns", None)
    if cached is not None:
        return cached
    columns: list[str] = []
    try:
        from datamate.ingest.shop_readme import load_shop_readme
        readme = load_shop_readme(ws.dir_path) if getattr(ws, "dir_path", None) else None
        for section in getattr(readme, "sections", None) or []:
            for header, description in section.columns.items():
                columns.append(f"{header}: {description.strip()}" if description.strip() else header)
    except Exception:  # noqa: BLE001  no README: the loaded headers below
        logger.debug("criterion judge: README not read", exc_info=True)
    if not columns:
        for frame in (getattr(ws, "tables", {}) or {}).values():
            columns += [str(c) for c in getattr(frame, "columns", []) if not str(c).startswith("_")]
    seen: set[str] = set()
    unique = [c for c in columns if not (c in seen or seen.add(c))][:MAX_COLUMNS]
    try:
        ws._judge_columns = unique
    except Exception:  # noqa: BLE001  a frozen workspace: no cache
        pass
    return unique


def _turn(columns: list[str], question: str) -> str:
    listed = "\n".join(f"- {c}" for c in columns) or "- (không có)"
    return f"Các cột dữ liệu của cửa hàng:\n{listed}\n\nCâu hỏi: {question}"


def messages(question: str, columns: list[str]) -> list[dict[str, str]]:
    turns = [{"role": "system", "content": SYSTEM_PROMPT}]
    for shot_columns, shot_question, reply in FEW_SHOTS:
        turns += [{"role": "user", "content": _turn(shot_columns, shot_question)},
                  {"role": "assistant", "content": reply}]
    return turns + [{"role": "user", "content": _turn(columns, question)}]


def verdict(text: Optional[str]) -> Optional[bool]:
    """True for a "CÓ" reply, False for "KHÔNG", None for anything else; the last line decides."""
    lines = [line for line in (text or "").splitlines() if line.strip()]
    words = fold_tokens(lines[-1]) if lines else []
    if not words:
        return None
    if words[0] == "co":
        return True
    if words[0] == "khong":
        return False
    return None


def recorded(question: str, ws: Any, url: Optional[str] = None, timeout: float = 60) -> Optional[bool]:
    """Whether the shop's data records the ranking's criterion, by the base model; None without one."""
    url = url or os.environ.get("DATAMATE_JUDGE_URL")
    if not url:
        return None
    body = json.dumps({"model": os.environ.get("DATAMATE_JUDGE_MODEL", BASE_MODEL),
                       "messages": messages(question, shop_columns(ws)),
                       "max_tokens": 64, "temperature": 0.0, "seed": 0}).encode("utf-8")
    request = urllib.request.Request(f"{url.rstrip('/')}/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = json.loads(response.read().decode("utf-8"))["choices"][0]["message"]["content"]
    except Exception as error:  # noqa: BLE001  no judge: the check withholds as before
        logger.warning("criterion judge failed: %s", error)
        return None
    model_call("judge", raw)
    return verdict(raw)
