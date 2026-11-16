"""Normalise noisy Vietnamese questions: abbreviations, teencode, telex leftovers, typos.

Shop owners write questions like chat messages: "th5 shop mik dc bn đh z",
"kòn nợ", "nhaapj hàng", "nhap hagn", "doanhthu". This module rewrites such
tokens to plain Vietnamese and leaves everything else untouched:

* money shorthand is spelled out ("3tr7" -> "3.700.000 đồng", "119k" -> "119.000 đồng");
  other tokens with digits ("400mg", "nv005", "1.5m") are kept;
* words of the shop's own data (product, group, customer, staff names) are
  passed in as `protected` and never changed;
* a generic correction is applied only when the result is a known word of
  well-typed questions (datamate/resources/question_vocab.json).

The output keeps the original text with replaced words, so P0 code that reads
accented text still works, plus an accent-folded form for matching.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Iterable, Optional

from datamate.paths import RESOURCES

VOCAB_PATH = RESOURCES / "question_vocab.json"
# "có nhiêu mặt hàng", "nhiêu z": "nhiêu" alone asks how many (not "nhiều", many)
LONE_HOW_MANY = re.compile(r"(?<!\w)(?<!bao )(?<!bấy )(?<!bây )nhiêu(?!\w)", re.IGNORECASE)

# Accent-folded token -> replacement: common Vietnamese chat short forms (dthu, bnhiu, ...).
TOKEN_MAP: dict[str, str] = {
    # how much / how many
    "bn": "bao nhiêu", "bnhiu": "bao nhiêu", "bnhieu": "bao nhiêu", "bnhui": "bao nhiêu",
    "bna": "bao nhiêu", "nhiu": "nhiêu",
    # common words
    "dthu": "doanh thu", "dc": "được", "ko": "không", "k": "không", "hok": "không", "hem": "không", "thia": "thế",
    "z": "vậy", "zay": "vậy", "zi": "vậy", "dza": "vậy", "dzay": "vậy", "j": "gì",
    "zo": "vô", "zia": "về", "za": "ra", "mik": "mình", "mk": "mình", "mjk": "mình",
    "hnay": "hôm nay", "hqua": "hôm qua", "ni": "này", "trc": "trước", "vs": "với",
    "nhut": "nhất", "nhta": "nhất", "ngui": "người", "kon": "còn", "kua": "của", "ka": "cả",
    "cko": "cho", "jum": "giùm", "jup": "giúp", "trog": "trong", "tog": "tổng", "cog": "cộng",
    "dag": "đang", "tih": "tính", "bih": "bình", "bit": "biết", "mun": "muốn", "wan": "quán",
    "wa": "qua", "sop": "shop", "lne": "lên", "lenn": "lên", "nhug": "những", "rui": "rồi",
    "thg": "tháng", "nguog": "ngưỡng", "thags": "tháng", "nayf": "này", "leen": "lên", "thangs": "tháng", "xuaats": "xuất", "its": "ít", "nhìu": "nhiều",
    "gaanf": "gần", "hangf": "hàng", "tuafn": "tuần", "khoog": "không", "cuwar": "của",
    # domain abbreviations
    "bquan": "bình quân", "bq": "bình quân",
    "ln": "lợi nhuận", "loinhuan": "lợi nhuận",
    "gvon": "giá vốn", "giavon": "giá vốn",
    "tonkho": "tồn kho", "tkho": "tồn kho", "xkho": "xuất kho", "nkho": "nhập kho",
    "conno": "còn nợ", "muano": "mua nợ",
    "banra": "bán ra", "homnay": "hôm nay", "homqua": "hôm qua",
    "ckhoan": "chuyển khoản", "doanhthu": "doanh thu",
    "gianhap": "giá nhập", "giaban": "giá bán",
    "nhaphang": "nhập hàng", "xuathang": "xuất hàng", "banhang": "bán hàng",
    "trahang": "trả hàng", "huydon": "huỷ đơn", "donhuy": "đơn huỷ",
    "khachhang": "khách hàng", "nhanvien": "nhân viên", "donhang": "đơn hàng", "soluong": "số lượng",
    "sp": "sản phẩm", "ncc": "nhà cung cấp", "nv": "nhân viên", "kh": "khách hàng",
    "dh": "đơn hàng", "hsd": "hạn sử dụng", "sl": "số lượng", "slg": "số lượng", "cos": "có", "ddown": "đơn", "ddon": "đơn", "ddh": "đơn hàng", "đdown": "đơn",
    "dthuu": "doanh thu", "dso": "doanh thu", "aov": "giá trị trung bình một đơn",
    "tingting": "chuyển khoản", "ting": "chuyển khoản", "loc": "lốc", "ket": "két",
}
# Lower-case original token -> replacement, where the folded form is ambiguous
# ("mô" means nào, but "mo" may be mỡ or mơ in a product name).
ORIGINAL_MAP: dict[str, str] = {
    "mô": "nào", "rứa": "vậy", "mí": "mấy", "dảm": "giảm", "xố": "số", "nệ": "lệ", "dề": "về",
    "đượt": "được", "lựơt": "lượt", "kó": "có", "nhìu": "nhiều", "bìn": "bình", "tền": "tiền",
}
MONTH_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    # Glued compound: dthuthang5 -> doanh thu tháng 5
    (re.compile(r"\b(?:dthu|doanhthu)\s*(?:thang|tháng|th)\s*(\d{1,2})\b", re.IGNORECASE), r"doanh thu tháng \1"),
    # Glued month: thang5/2026, tháng5/2026, thg5/2026, th5/2026
    (re.compile(r"(?<![\w/])(?:[Tt]háng|[Tt]hang|[Tt]hg)\s*(\d{1,2})(?=[/.-]\d|\b)"), r"tháng \1"),
    (re.compile(r"(?<![\w/])[Tt]h\s?(\d{1,2})(?=\b)"), r"tháng \1"),          # th3/2026, Th 7
    (re.compile(r"(?<![\w/])[Tt](\d{1,2})(?=/\d)"), r"tháng \1"),              # T5/2025 (not "T5" = thứ Năm)
    (re.compile(r"(?<![\w/])[Tt]h(?=\s+(?:này|nay|ni|trước|trc|truoc|sau|rồi|roi)\b)"), "tháng"),
    # unmarked "thang này", "tuan truoc", "nam ngoai": engine_core.temporal reads the marked words only
    (re.compile(r"(?<![\w/])[Tt]hang(?=\s+(?:này|nay|ni|trước|trc|truoc|sau|rồi|roi|\d))"), "tháng"),
    (re.compile(r"(?<![\w/])[Tt]uan(?=\s+(?:này|nay|ni|trước|trc|truoc|sau|rồi|roi)\b)"), "tuần"),
    (re.compile(r"(?<![\w/])[Nn]am(?=\s+(?:này|nay|ni|trước|trc|truoc|ngoái|ngoai|rồi|roi|\d{4}))"), "năm"),
    # a two-digit year after a month ("th 5/25") is 2025: left short, "25" reads as a "top 25"
    (re.compile(r"(?<![\w/])([Tt]háng\s*(?:1[0-2]|0?[1-9]))\s*/\s*(\d{2})(?![\d/])"), r"\1/20\2"),
    # "Ca th8/2025 bán bao nhiêu" is "cả tháng 8": a shift names its part of the day (ca sáng, ca chiều)
    (re.compile(r"(?<![\w/])([Cc])a(?=\s+(?:tháng|thang|th\s?\d|tuần|tuan|năm|nam|quý|quy|ngày|ngay)\b)"), r"\1ả"),
    # months written as words ("tháng ba quán có bao nhiêu đơn huỷ"), the longest first
    *((re.compile(rf"(?<![\w/])([Tt])háng {word}(?![\w/])"), rf"\1háng {number}")
      for word, number in (("mười một", 11), ("mười hai", 12), ("một", 1), ("giêng", 1), ("hai", 2), ("ba", 3), ("tư", 4),
                           ("bốn", 4), ("sáu", 6), ("bảy", 7), ("tám", 8), ("chín", 9), ("mười", 10), ("chạp", 12))),
    # "tới chừ", "đến giờ" are up to now; unmarked "dau nam den" gets its "tu"
    (re.compile(r"(?<![\w/])(?:tới|đến) (?:chừ|giờ)(?![\w/])", re.IGNORECASE), "đến hôm nay"),
    (re.compile(r"(?<![\w/])(?:toi|den) (?:chu|gio)(?![\w/])", re.IGNORECASE), "den hom nay"),
    # "tháng năm" is May unless a year or "nay / ngoái" follows ("tháng năm ngoái" is not a month)
    (re.compile(r"(?<![\w/])([Tt])háng năm(?!\s*(?:nay|ngoái|ngoai|trước|truoc|rồi|roi|\d|năm|nam))(?![\w/])"), r"\1háng 5"),
    # "DT" in capitals is doanh thu; "lên hay xuống" is "tăng hay giảm"; "bữa" counted is a day
    (re.compile(r"(?<![\w/])DT(?![\w/])"), "doanh thu"),
    (re.compile(r"(?<![\w/])lên hay xuống|lên xuống(?![\w/])", re.IGNORECASE), "tăng hay giảm"),
    (re.compile(r"(?<![\w/])len hay xuong|len xuong(?![\w/])", re.IGNORECASE), "tang hay giam"),
    (re.compile(r"(?<![\w/])((?:bao nhiêu|mấy|bao nhieu|may|bn|bnhiu) )(?:bữa|bua)(?![\w/])", re.IGNORECASE), r"\1ngày"),
    (re.compile(r"(?<!tu )(?<!Tu )(?<![\w/])([Dd])au nam (den|toi)(?![\w/])"), r"tu dau nam \2"),
    (re.compile(r"(?<!từ )(?<!tu )(?<!Từ )(?<!Tu )(?<![\w/])[Đđ]ầu năm (?:đến|tới)(?![\w/])"), "từ đầu năm đến"),
    # "năm nay tính tới hôm nay" is from 1/1 to today, not today alone
    (re.compile(r"(?<![\w/])([Nn])ăm nay,? tính (?:tới|đến) (?:hết )?(?=hôm nay|bữa nay|nay\b)"), r"\1ăm nay, từ đầu năm đến "),
    (re.compile(r"(?<![\w/])[Nn](?:am|ăm) nay,? tinh (?:toi|den) (?:het )?(?=hom nay|bua nay|nay\b)"), "nam nay, tu dau nam den "),
    (re.compile(r"(?<![\w/])[Bb]ữa nay(?![\w/])", re.IGNORECASE), "hôm nay"),
    (re.compile(r"(?<![\w/])[Bb]ua nay(?![\w/])", re.IGNORECASE), "hôm nay"),
    (re.compile(r"(?<![\w/])[Bb]ữa qua(?![\w/])", re.IGNORECASE), "hôm qua"),
    (re.compile(r"(?<![\w/])[Bb]ua qua(?![\w/])", re.IGNORECASE), "hôm qua"),
)
# No "tỷ"/"tỉ": "tỉ lệ" follows a year ("tháng 4/2026 tỉ lệ huỷ") and "2 tỷ" counts
# bacteria in a product name (Enterogermina 2 tỷ/5ml); shop questions do not ask in tỷ.
_SCALES = {"k": 1_000, "nghìn": 1_000, "nghin": 1_000, "ngàn": 1_000, "ngan": 1_000,
           "tr": 1_000_000, "triệu": 1_000_000, "trieu": 1_000_000, "củ": 1_000_000}  # "12 củ" is 12 triệu
# "3tr7", "1tr250", "50k5": the digits after the scale are its fraction (3,7 triệu).
_MONEY_GLUED = re.compile(r"(?<![\w.,/])(\d+)(k|tr)(\d{1,3})(?![\w.,])", re.IGNORECASE)
# "100k", "1.5tr" glued to the number; "1,8 triệu", "200 nghìn" may take a space
# ("5kg", "250g" are not money; a number after "/" is part of a date).
# "củ" is triệu only before "trở lên / đồng / tiền" or the end ("2 củ sạc" is two chargers)
_MONEY_SCALED = re.compile(r"(?<![\w.,/])(\d+(?:[.,]\d+)?)(?:(k|tr)|\s?(nghìn|nghin|ngàn|ngan|triệu|trieu|củ(?=\s*(?:trở|tro|đồng|dong|tiền|tien|[?.,!]|$))))(?![\w])",
                           re.IGNORECASE)


def _dong(value: float) -> str:
    return f"{int(round(value)):,}".replace(",", ".") + " đồng"


def money_shorthand(text: str) -> str:
    """Spell money shorthand as a number of dong: '3tr7' -> '3.700.000 đồng', '100k' -> '100.000 đồng'."""
    text = _MONEY_GLUED.sub(lambda m: _dong((int(m[1]) + float("0." + m[3])) * _SCALES[m[2].lower()]), text)

    def scaled(m: re.Match) -> str:
        number = m[1]
        # "1.800" with a scale is a decimal written with a dot only when it is not a thousands group
        value = float(number.replace(",", ".")) if not re.fullmatch(r"\d{1,3}(?:\.\d{3})+", number) else float(number.replace(".", ""))
        return _dong(value * _SCALES[(m[2] or m[3]).lower()])

    return _MONEY_SCALED.sub(scaled, text)


COLLOCATION_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    # "vâu chơ", "vau cho", "vâuchơ": voucher written as it sounds
    (re.compile(r"\b(?:vâu|vau)\s?(?:chơ|chờ|cho|chơr)\b(?!\s+(?:khách|khach|mình|minh|em|anh|chị|chi))", re.IGNORECASE), "voucher"),
    # Revenue & monetary expressions
    (re.compile(r"\b(?:doan|doang|dthu|dthuu)\s+thu\b", re.IGNORECASE), "doanh thu"),
    (re.compile(r"\bdoanh\s+so\b", re.IGNORECASE), "doanh thu"),
    (re.compile(r"\btien\s+thu\s+ve\b", re.IGNORECASE), "doanh thu"),
    (re.compile(r"\bkiem\s+duoc\s+bao\s+nhieu\s+tien\b", re.IGNORECASE), "doanh thu bao nhiêu"),
    (re.compile(r"\bthu\s+ve\s+bao\s+nhieu\s+tien\b", re.IGNORECASE), "doanh thu bao nhiêu"),
    (re.compile(r"\bthu\s+duoc\s+bao\s+nhieu\s+tien\b", re.IGNORECASE), "doanh thu bao nhiêu"),
    (re.compile(r"\bthu\s+dc\s+bao\s+nhieu\s+tien\b", re.IGNORECASE), "doanh thu bao nhiêu"),
    (re.compile(r"\bthu\s+duoc\s+bn\b", re.IGNORECASE), "doanh thu bao nhiêu"),
    (re.compile(r"\bthu\s+dc\s+bn\b", re.IGNORECASE), "doanh thu bao nhiêu"),
    # Product expressions
    (re.compile(r"\bsan\s+phan\b", re.IGNORECASE), "sản phẩm"),
    (re.compile(r"\bsan\s+phamm\b", re.IGNORECASE), "sản phẩm"),
    # "dn hàng": "đơn hàng" with a letter dropped ("dn" alone may be "doanh nghiệp")
    (re.compile(r"\bdn\s+(?=h[aà]ng\b)", re.IGNORECASE), "đơn "),
    (re.compile(r"\bmat\s+hnag\b", re.IGNORECASE), "mặt hàng"),
    (re.compile(r"\bmat\s+han\b", re.IGNORECASE), "mặt hàng"),
    # Order expressions ("o đờ" is "order"; unmarked "o do" is "ở đó", so only the marked spellings)
    (re.compile(r"(?<!\w)(?:[oô]\s?-?\s?đờ|order|oder)(?!\w)", re.IGNORECASE), "đơn"),
    (re.compile(r"\bdon\s+han\b", re.IGNORECASE), "đơn hàng"),
    (re.compile(r"\bdon\s+hnag\b", re.IGNORECASE), "đơn hàng"),
    # Customer expressions
    (re.compile(r"\bkhach\s+han\b", re.IGNORECASE), "khách hàng"),
    (re.compile(r"\bkhach\s+hnag\b", re.IGNORECASE), "khách hàng"),
    (re.compile(r"\bnguoi\s+mua\b", re.IGNORECASE), "khách hàng"),
    # Debt expressions
    (re.compile(r"\b(?:van\s+)?con\s+dang\s+no\b", re.IGNORECASE), "còn nợ"),
    (re.compile(r"\bdang\s+no\b", re.IGNORECASE), "còn nợ"),
    (re.compile(r"\bchua\s+tra\s+(?:het\s+)?no\b", re.IGNORECASE), "còn nợ"),
    (re.compile(r"\bcon\s+thieu\s+no\b", re.IGNORECASE), "còn nợ"),
    # Math & Stats expressions
    (re.compile(r"\btrung\s+bin\b", re.IGNORECASE), "trung bình"),
    (re.compile(r"\btrung\s+bih\b", re.IGNORECASE), "trung bình"),
    (re.compile(r"\bti\s+le\b", re.IGNORECASE), "tỉ lệ"),
    (re.compile(r"\bty\s+le\b", re.IGNORECASE), "tỉ lệ"),
    (re.compile(r"\btang\s+trg\b", re.IGNORECASE), "tăng trưởng"),
    (re.compile(r"\btang\s+truog\b", re.IGNORECASE), "tăng trưởng"),
    # Rankings & extremes
    (re.compile(r"\bkhung\s+nhat\b", re.IGNORECASE), "nhiều nhất"),
    (re.compile(r"\bbét\s+nhất\b", re.IGNORECASE), "ít nhất"),
    (re.compile(r"\bbet\s+nhat\b", re.IGNORECASE), "ít nhất"),
    (re.compile(r"\be\s+nhat\b", re.IGNORECASE), "ít nhất"),
    (re.compile(r"\btop\s+1\b", re.IGNORECASE), "cao nhất"),
    # "top năm món" is top 5 (not "top năm 2025")
    *((re.compile(rf"(?<!\w)([Tt]op)\s+{word}(?!\w)(?!\s*\d)", re.IGNORECASE), rf"\1 {number}")
      for word, number in (("hai", 2), ("ba", 3), ("bốn", 4), ("bon", 4), ("năm", 5), ("sáu", 6),
                           ("bảy", 7), ("tám", 8), ("mười", 10), ("muoi", 10))),
    # Southern speech: "bữa nào" is which day, "xi ô đi" is COD, "cất hàng" is buying stock in
    (re.compile(r"(?<!\w)(?:bữa|bua)\s+(?:nào|nao)(?!\w)", re.IGNORECASE), "ngày nào"),
    (re.compile(r"(?<!\w)xi\s?-?\s?[ôo]\s?-?\s?(?:đi|di)(?!\w)", re.IGNORECASE), "COD"),
    (re.compile(r"(?<!\w)cất\s+hàng(?!\w)", re.IGNORECASE), "nhập hàng"),
    # "đánh hàng về" is buying stock in too; "ngàynào" glued is "ngày nào"; "bq mỗi đơn" is the average
    (re.compile(r"(?<!\w)đánh\s+hàng(?:\s+về)?(?!\w)|(?<!\w)danh\s+hang\s+ve(?!\w)", re.IGNORECASE), "nhập hàng"),
    (re.compile(r"(?<!\w)(ngày|ngay|tháng|thang|món|mon|hàng|hang|khách|khach)(nào|nao)(?!\w)", re.IGNORECASE), r"\1 \2"),
    (re.compile(r"(?<!\w)bq(?=\s+(?:mỗi|moi|một|mot|1)(?!\w))", re.IGNORECASE), "bình quân"),
    (re.compile(r"\bso\s+1\b", re.IGNORECASE), "cao nhất"),
    # Relative time expressions
    (re.compile(r"\bthang\s+vua\s+(?:qua|roi)\b", re.IGNORECASE), "tháng trước"),
    (re.compile(r"\btuan\s+vua\s+(?:qua|roi)\b", re.IGNORECASE), "tuần trước"),
    (re.compile(r"\btháng\s+vừa\s+(?:qua|rồi)\b", re.IGNORECASE), "tháng trước"),
    (re.compile(r"\btuần\s+vừa\s+(?:qua|rồi)\b", re.IGNORECASE), "tuần trước"),
    # Slang revenue / money making
    (re.compile(r"\b(?:ca\s+kiem|lum\s+duoc|lụm\s+được|kiem\s+dc|thu\s+ve\s+dc|bo\s+tui)\s+(?:duoc\s+)?(?:bao\s+nhieu|bn|may)\b", re.IGNORECASE), "doanh thu bao nhiêu"),
    (re.compile(r"\bkiem\s+(?:dc|duoc)\s+(?:bao\s+nhieu|bn|may)\s+tien\b", re.IGNORECASE), "doanh thu bao nhiêu"),
    (re.compile(r"\bthu\s+(?:ve|duoc|dc)\s+(?:tong\s+cong\s+)?(?:bao\s+nhieu|bn|may)\s+tien\b", re.IGNORECASE), "doanh thu bao nhiêu"),
    # Slang cancelled / returned orders
    # "bom"/"bung" alone is a pump or a belly ("May bom nuoc", "dau bung"): only next to an order
    (re.compile(r"\b(?:don\s+(?:bi\s+)?|bi\s+)(?:boom|bom|bung)(?:\s+(?:don|hang))?\b", re.IGNORECASE), "đơn bị huỷ"),
    (re.compile(r"\b(?:khach\s+)?(?:bom|bung)\s+(?:don|hang)\b", re.IGNORECASE), "đơn bị huỷ"),
    (re.compile(r"\bhang\s+(?:bi\s+)?quay\s+(?:dau|xe)\b", re.IGNORECASE), "hàng trả lại"),
    (re.compile(r"\b(?:don\s+)?quay\s+(?:dau|xe)\b", re.IGNORECASE), "hàng trả lại"),
    # Debt slang expressions
    (re.compile(r"\bmua\s+chiu\b", re.IGNORECASE), "mua nợ"),
    (re.compile(r"\bcho\s+(?:mua\s+)?thieu\b", re.IGNORECASE), "cho nợ"),
    (re.compile(r"\bgoi\s+dau\b", re.IGNORECASE), "ghi nợ"),
    (re.compile(r"\btreo\s+no\b", re.IGNORECASE), "còn nợ"),
    (re.compile(r"\bom\s+no\b", re.IGNORECASE), "còn nợ"),
    # Unsold / Stock slang
    (re.compile(r"\b(?:hang|mat\s+hang|mon)\s+dap\s+chieu\b", re.IGNORECASE), "mặt hàng ế"),
    (re.compile(r"\b(?:hang|mat\s+hang|mon)\s+ngam\s+kho\b", re.IGNORECASE), "mặt hàng ế"),
    (re.compile(r"\b(?:hang|mat\s+hang|mon)\s+nam\s+kho\b", re.IGNORECASE), "mặt hàng ế"),
    (re.compile(r"\bban\s+khong\s+troi\b", re.IGNORECASE), "bán không được"),
    (re.compile(r"\bkhong\s+ai\s+ngo\s+ngang\b", re.IGNORECASE), "không bán được"),
    # Best-seller expressions
    (re.compile(r"\b(?:ban\s+)?dat\s+nhu\s+tom\s+tuoi\b", re.IGNORECASE), "bán chạy nhất"),
    # keeps "hàng": "3 mat hang hot nhat" is still three items
    (re.compile(r"\b(hang\s+)hot\s+nhat\b", re.IGNORECASE), r"\1bán chạy nhất"),
    (re.compile(r"\bchay\s+hang\s+nhat\b", re.IGNORECASE), "bán chạy nhất"),
    (re.compile(r"\bhut\s+khach\s+nhat\b", re.IGNORECASE), "bán chạy nhất"),
    # Customer slang
    (re.compile(r"\bkhach\s+(?:ruot|quen)\b", re.IGNORECASE), "khách thân thiết"),  # "khách mới" is a new customer, not a loyal one
    (re.compile(r"\bkhach\s+vang\s+lai\b", re.IGNORECASE), "khách lẻ"),
    (re.compile(r"\bkhach\s+qua\s+duong\b", re.IGNORECASE), "khách lẻ"),
    # Money slang: "3 củ" -> 3 triệu đồng, "5 loét" -> 500.000 đồng
    (re.compile(r"(?<![\w.,/])(\d+)\s*(?:củ|cu)\b(?!\s*(?:cải|cai|dền|den|khoai|sắn|san|hành|hanh|tỏi|toi|gừng|gung|sả|sa|đậu|dau|sạc|sac|loa))", re.IGNORECASE), r"\1 triệu đồng"),
    (re.compile(r"(?<![\w.,/])(\d+)\s*(?:loét|loet|xị|xi)\b(?!\s*(?:rượu|ruou|nước|nuoc))", re.IGNORECASE), r"\100.000 đồng"),
    (LONE_HOW_MANY, "bao nhiêu"),
    # "Thang nay toi gio" without marks is this month; "mấy tháng nay" (lately) is not one month
    (re.compile(r"(?<!\w)(?<!mấy )(?<!may )(?<!các )(?<!cac )(?<!vài )(?<!vai )(?<!những )(?<!nhung )(?<!\d )"
                r"(tháng|tuần|tuan)\s+nay(?!\w)", re.IGNORECASE), r"\1 này"),

)


def strip_conversational_noise(text: str) -> str:
    """Strip chat greetings, filler vocatives and polite particles."""
    s = text.strip()
    for _ in range(4):
        prev = s
        s = re.sub(
            r"^(?:(?:alo\s+)?(?:shop|ad|admin|quan|quán|tiệm|tiem|sop|bạn|ban)\s*(?:ơi|oi)\s*[,:\s]*)\s*",
            "", s, flags=re.IGNORECASE
        )
        s = re.sub(
            # every word ends at a word bound: "hoi hom nay" keeps its "hom", "hỏi lãi" its "lãi"
            r"^(?:(?:cho\s+\b(?:em|minh|mk|mik|mình|tớ|to|e|ad|m)\b\s+)?(?:hỏi|hoi|check|xem|biết|biet)(?!\w)\s*(?:(?:giúp|giup|dùm|dum|hộ|ho)[sfrxj]?(?!\w))?\s*(?:cho\s+)?(?:\b(?:em|minh|mk|mik|mình|tớ|to|e|ad|m|shop)\b)?\s*(?:(?:là|la|với|voi)(?!\w))?\s*[,:\s]*)\s*",
            "", s, flags=re.IGNORECASE
        )
        s = re.sub(
            r"^(?:(?:xem|check)\s+(?:giúp|giup|dùm|dum|hộ|ho)[sfrxj]?(?!\w)\s*(?:cho\s+)?(?:\b(?:em|minh|mk|mik|mình|ad|shop)\b)?\s*[,:\s]*)\s*",
            "", s, flags=re.IGNORECASE
        )
        s = re.sub(
            r"^(?:(?:tính|tinh)\s+(?:giúp|giup|dùm|dum|hộ|ho)[sfrxj]?(?!\w)\s*(?:cho\s+)?(?:\b(?:em|minh|mk|mik|mình|ad|shop)\b)?\s*[,:\s]*)\s*",
            "", s, flags=re.IGNORECASE
        )
        if s == prev:
            break

    # Trailing chat particles targeting shop/ad or polite fillers
    s = re.sub(
        r"[,?\s]+(?:với ạ|voi a|giúp em|giup em|giúp mình|giup minh|được không|dc ko|duoc khong|ko ạ|không ạ|khong a|vậy ạ|vay a|vậy shop|vay shop|z shop|zi shop|dzay shop|nhé shop|nhe shop|nha shop|ạ shop|a shop|nha ad|nhé ad|nhe ad|z ad)\s*[?!.\s]*$",
        "?", s, flags=re.IGNORECASE
    )
    return s.strip()


_WORD = re.compile(r"[^\W_]+", re.UNICODE)
# Counting units of the shops (folded); real words even when a question has no marks.
UNIT_WORDS = {
    "bich", "loc", "thung", "vi", "vien", "hop", "chai", "lon", "goi", "tuyp", "ong", "lo", "cai", "cay",
    "tui", "bao", "kg", "met", "cuon", "tam", "bo", "doi", "chiec", "may", "ly", "dia", "to", "phan",
    "xe", "khoi", "bao", "bin", "binh", "can", "mieng", "hu", "vi", "ket", "set", "suat",
}


def fold(text: str) -> str:
    """Lower-case, strip Vietnamese marks, đ -> d."""
    text = unicodedata.normalize("NFD", str(text).lower())
    return "".join(c for c in text if unicodedata.category(c) != "Mn").replace("đ", "d")


def fold_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", fold(text))


_ONSET = r"(?:ngh|ng|nh|ch|gh|gi|kh|ph|qu|th|tr|b|c|d|g|h|k|l|m|n|p|r|s|t|v|x)?"
_VOWELS = ("ieu|yeu|oai|oay|oeo|uay|uoi|uou|uya|uye|uyu|ai|ao|au|ay|eo|eu|ia|ie|iu|oa|oe|oi|ua|ue|ui|uo|uu|uy|ya|ye"
           "|a|e|i|o|u|y")
_SYLLABLE = re.compile(rf"{_ONSET}(?:{_VOWELS})(?:ng|nh|ch|c|m|n|p|t)?")


def is_syllable(token: str) -> bool:
    """True when an accent-folded token has the shape of one Vietnamese syllable.

    "tiem", "nghe", "quen" are real words typed without marks; "hagn", "nguog",
    "duco", "tieenf" are not syllables, so only those are treated as typos.
    """
    return bool(_SYLLABLE.fullmatch(token))


def telex_decode(token: str) -> str:
    """Undo telex leftovers in an accent-folded token: nhaapj -> nhap, dduowcj -> duoc."""
    t = token
    if len(t) > 2 and t[-1] in "sfrxj":
        t = t[:-1]
    t = t.replace("dd", "d")
    t = re.sub(r"aa|aw", "a", t)
    t = t.replace("ee", "e")
    t = re.sub(r"oo|ow", "o", t)
    return t.replace("uw", "u")


@lru_cache(maxsize=1)
def load_vocab() -> dict[str, int]:
    if not VOCAB_PATH.is_file():
        return {}
    return json.loads(VOCAB_PATH.read_text(encoding="utf-8"))


def _edit1(a: str, b: str) -> bool:
    """Damerau distance exactly 1 (insert, delete, substitute, swap neighbours)."""
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        diff = [i for i in range(len(a)) if a[i] != b[i]]
        return len(diff) == 1 or (len(diff) == 2 and diff[1] == diff[0] + 1
                                  and a[diff[0]] == b[diff[1]] and a[diff[1]] == b[diff[0]])
    short, long_ = (a, b) if len(a) < len(b) else (b, a)
    return any(long_[:i] + long_[i + 1:] == short for i in range(len(long_)))


def _spell(token: str, vocab: dict[str, int]) -> Optional[str]:
    """Most frequent known word one edit away, if clearly the best (len >= 4)."""
    if len(token) < 4:
        return None
    candidates = sorted(((n, w) for w, n in vocab.items() if n >= 5 and _edit1(token, w)), reverse=True)
    if not candidates:
        return None
    if len(candidates) > 1 and candidates[1][0] * 2 > candidates[0][0]:
        return None  # two plausible corrections: leave it
    return candidates[0][1]


def _drop_extra(word: str, vocab: dict[str, int]) -> Optional[str]:
    """A marked word with a letter typed twice ("thángg", "kháchh", "nhiêuu") -> the known word.

    Only a doubled letter is dropped: "từg" is "từng" short of a letter, not "từ" with one more.
    The word keeps its marks, so later rules that read marked words ("tháng 9") still match.
    """
    candidates: dict[str, int] = {}
    for i in range(1, len(word)):
        if word[i].lower() != word[i - 1].lower():
            continue
        shorter = word[:i] + word[i + 1:]
        folded = fold(shorter)
        if vocab.get(folded, 0) >= 5 and is_syllable(folded):
            candidates[shorter] = vocab[folded]
    ranked = sorted(candidates.items(), key=lambda item: -item[1])
    if not ranked or (len(ranked) > 1 and fold(ranked[1][0]) != fold(ranked[0][0]) and ranked[1][1] * 2 > ranked[0][1]):
        return None  # nothing known, or two plausible words: leave it
    return ranked[0][0]


def _split_glued(token: str, vocab: dict[str, int]) -> Optional[str]:
    """doanhthu -> doanh thu, when both halves are common words."""
    if len(token) < 6:
        return None
    best = None
    for i in range(2, len(token) - 1):
        left, right = token[:i], token[i:]
        if vocab.get(left, 0) >= 20 and vocab.get(right, 0) >= 20:
            score = min(vocab[left], vocab[right])
            if best is None or score > best[0]:
                best = (score, f"{left} {right}")
    return best[1] if best else None


@dataclass
class NormalizedQuestion:
    original: str
    text: str                      # original wording with corrected words
    folded: str                    # accent-folded tokens of `text`, space separated
    changes: list[tuple[str, str, str]] = field(default_factory=list)  # (before, after, rule)
    unknown: list[str] = field(default_factory=list)                   # words left unrecognised


def normalize_question(question: str, protected: Iterable[str] = (), vocab: Optional[dict[str, int]] = None,
                       context: bool = True) -> NormalizedQuestion:
    """Rewrite abbreviations and typos; `protected` holds folded words of the shop's data.

    `context`: also mend unread words by their neighbours (question/context_speller.py); only
    when the shop's words are given, so a name or a fee line ("Phí ship") is never mended."""
    vocab = load_vocab() if vocab is None else vocab
    keep = set(protected)
    changes: list[tuple[str, str, str]] = []
    text = question
    for pattern, replacement in MONTH_RULES:
        new = pattern.sub(replacement, text)
        if new != text:
            changes.append((text, new, "month_shorthand"))
            text = new
    new = money_shorthand(text)
    if new != text:
        changes.append((text, new, "money_shorthand"))
        text = new

    # Strip conversational noise
    stripped = strip_conversational_noise(text)
    if stripped != text:
        changes.append((text, stripped, "conversational_strip"))
        text = stripped

    # Domain collocations
    for pattern, replacement in COLLOCATION_RULES:
        new = pattern.sub(replacement, text)
        if new != text:
            changes.append((text, new, "domain_collocation"))
            text = new

    unknown: list[str] = []
    out: list[str] = []
    position = 0
    for index, match in enumerate(_WORD.finditer(text)):
        out.append(text[position:match.start()])
        position = match.end()
        word = match.group(0)
        lower, folded = word.lower(), fold(word)
        replacement, rule = None, None
        if any(ch.isdigit() for ch in folded) or folded in keep:
            pass
        elif lower in ORIGINAL_MAP:
            replacement, rule = ORIGINAL_MAP[lower], "abbreviation"
            if folded == "nhiu" and fold(out[-2] if len(out) > 1 else "").endswith("bao"):
                replacement = "nhiêu"  # "bao nhìu" is "bao nhiêu"
        elif folded == "nhi" and fold(out[-2] if len(out) > 1 else "").endswith("bao"):
            replacement, rule = "nhiêu", "abbreviation"  # "giá bao nhỉ một ly": no question says "bao nhỉ"
        elif folded == "sop" and fold(out[-2] if len(out) > 1 else "") in ("khach", "kh"):
            replacement, rule = "sộp", "abbreviation"  # "khách sộp nhất" (§3), not "khách shop"
        elif folded in TOKEN_MAP:
            replacement, rule = TOKEN_MAP[folded], "abbreviation"
        elif fold(word) != lower and folded.isalpha() and not is_syllable(folded) and folded not in vocab:
            # typed with marks but no Vietnamese syllable: a slip ("thángg"), not a word to keep
            replacement = _drop_extra(word, vocab)
            rule = "typo" if replacement else None
            if replacement is None and len(folded) > 1:
                unknown.append(word)
        elif (folded in vocab or folded in UNIT_WORDS or fold(word) != lower or not folded.isascii()
              or is_syllable(folded) or (index > 0 and word != lower)):
            # known word, unit, typed with Vietnamese marks, a real syllable typed
            # without marks ("tiem"), or a capitalised name ("Max"): never "corrected"
            pass
        else:
            decoded = telex_decode(folded)
            if decoded != folded and decoded in vocab and is_syllable(decoded):
                replacement, rule = decoded, "telex"
            else:
                replacement = _spell(folded, vocab)
                rule = "typo" if replacement else None
                if replacement is None:
                    replacement = _split_glued(folded, vocab)
                    rule = "glued" if replacement else None
            if replacement is None and len(folded) > 1:
                unknown.append(word)
        if replacement is not None and fold(replacement) != folded:
            changes.append((word, replacement, rule or ""))
            out.append(replacement)
        else:
            out.append(word)
    out.append(text[position:])
    # "baoo nhiêu": the lone "nhiêu" became "bao nhiêu" before "baoo" was read as "bao"
    normalized = re.sub(r"(?<!\w)bao\s+(bao nhiêu)(?!\w)", r"\1", "".join(out), flags=re.IGNORECASE)
    from datamate.question import context_speller  # weigh unread and mended words by their neighbours
    if context and keep and context_speller.enabled():
        slips = [(before, after) for before, after, rule in changes if rule in ("typo", "telex")]
        solid = set(vocab) | UNIT_WORDS  # real words, rare as they may be: never swapped
        mended_text, mended, still = context_speller.correct(normalized, unknown, slips, keep, solid,
                                                             name_pairs=_name_pairs(protected))
        if mended:  # the word rules read the mended words too ("bao nhiu" -> "bao nhiêu")
            again = normalize_question(mended_text, protected, vocab, context=False)
            changes.extend(mended + again.changes)
            normalized = again.text
            unknown = [w for w in again.unknown if fold(w) in {fold(u) for u in still}] + \
                      [w for w in again.unknown if fold(w) not in {fold(u) for u in unknown}]
    return NormalizedQuestion(question, normalized, " ".join(fold_tokens(normalized)), changes, unknown)


def _name_pairs(protected: Iterable[str]) -> frozenset[str]:
    """Word pairs of the shop's names, for mending a slip in a name; DATAMATE_NAME_SPELL=0: none."""
    import os
    if os.environ.get("DATAMATE_NAME_SPELL", "1") == "0":
        return frozenset()
    return getattr(protected, "pairs", frozenset())


class ShopWords(set):
    """Folded words of a shop's names, with `pairs`: the word pairs inside one name ("bia tiger").

    The pairs let a slip in a name be read by the name's other words (question/context_speller.py)."""
    pairs: frozenset[str] = frozenset()


def shop_vocabulary(ws: object) -> set[str]:
    """Folded words of names in a workspace: products, groups, customers, staff, suppliers.

    Cached on the workspace; builds the canonical views so catalog names are included.
    A ShopWords: its `pairs` are the word pairs inside each name.
    """
    cached = getattr(ws, "_shop_vocabulary", None)
    if cached is not None:
        return cached
    if getattr(ws, "_canonical_views", None) is None and hasattr(ws, "biz_id"):
        try:
            from datamate.ingest.canonical_views import get_canonical_views
            get_canonical_views(ws)
        except Exception:
            pass
    words = ShopWords()
    pairs: set[str] = set()

    def add(value: str) -> None:
        tokens = ["<n>" if any(ch.isdigit() for ch in t) else t for t in fold_tokens(value)]
        words.update(fold_tokens(value))
        pairs.update(f"{a} {b}" for a, b in zip(tokens, tokens[1:]))

    tables = getattr(ws, "tables", {}) or {}
    sales = tables.get("sales")
    if sales is not None:
        for column in ("_product", "_category", "_customer", "_seller", "_channel", "_payment_method", "_unit"):
            if column in sales:
                for value in sales[column].dropna().astype(str).unique():
                    add(value)
    views = getattr(ws, "_canonical_views", None)
    if views is not None:
        for frame in views.views.values():
            for column in ("product", "category", "supplier", "unit", "base_unit", "large_unit"):
                if column in frame:
                    for value in frame[column].dropna().astype(str).unique():
                        add(value)
    words.pairs = frozenset(pairs)
    try:
        ws._shop_vocabulary = words
    except AttributeError:
        pass
    return words
