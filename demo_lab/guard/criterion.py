"""A ranking's criterion that nothing in the shop's books measures (§7).

"Khách trung thực nhất", "nhân viên khó tính nhất", "món sang nhất": no column records
honesty, fussiness or class, so the ranking cannot be answered. P0 and the parser still
rank by some measure they pick (revenue, cancel rate), which is wrong whatever it is.

Traits are an open list: a list of them always misses the next one. What the books can
measure is a closed list: amounts, counts, prices, days, sizes and the rulebook's own
ranking terms (§3 "sộp", "trung thành", "đắt khách" ...). So a ranking question's
criterion, the words between the ranked thing and "nhất", is unmeasured when neither it
nor the rest of the question has a measurable word.

    criterion("Khách trung thực nhất tháng 10/2025 là ai?")   -> ["trung", "thuc"]
    unmeasured("Khách trung thực nhất tháng 10/2025 là ai?")  -> "trung thuc"
    unmeasured("Khách nào mua nhiều tiền nhất tháng 10?")       -> None

Words with a second, unmeasurable reading are kept only as pairs: "kho" is "kho" (stock)
and "khó" (fussy), "trung" starts "trung bình" and "trung thực", "lượng" ends "số lượng"
and "chất lượng", "số" is "số đơn" and "trong số" (among), "diem" is "điểm" and "điềm đạm".
"""

from __future__ import annotations

import re
from typing import Optional

from demo_lab.question.normalizer import fold_tokens

# The ranked thing: the criterion follows the last of these before "nhất"
# ("khách hàng nào có doanh thu cao nhất", "ai là nhân viên chăm chỉ nhất").
SUBJECTS = {"nao", "ai", "khach", "hang", "nv", "mon", "sp", "ncc", "ngay", "thang", "nam", "tuan", "nhom",
            "loai", "tho", "kenh", "bua", "hom", "buoi", "ca", "gio", "lo", "thuoc", "xe", "phong", "quan",
            "tiem", "shop", "item", "size", "mau", "may"}
SUBJECT_PAIRS = {"nhan vien", "san pham", "mat hang", "nha cung", "cung cap", "dien thoai", "dich vu",
                 "cua hang", "chi nhanh", "phuong thuc", "hinh thuc", "thuong hieu", "nhan hieu", "danh muc"}
# Words that carry no criterion of their own
FILLER = {"co", "duoc", "la", "thi", "the", "nhu", "rat", "hon", "cung", "ma", "va", "voi", "trong", "cac",
          "nhung", "mot", "nguoi", "minh", "cho", "hoi", "biet", "vay", "z", "a", "nhi", "nha", "ha", "dang",
          "da", "se", "luon", "de", "khi", "tu", "den", "o", "tai", "cua", "theo", "ay", "do", "nay"}
# What the books measure: sizes and ranks of a measure, what is measured, units, and the
# rulebook's ranking terms (§3)
MEASURES = {
    "nhieu", "it", "cao", "thap", "lon", "nho", "manh", "gan", "som", "muon", "moi", "cu", "dau", "cuoi",
    "lau", "duy", "tang", "giam", "dat", "mac", "re", "chay", "hot", "e", "vang", "hay", "deu", "nhanh",
    "tre", "qua", "het", "han", "ke", "tiep",
    "thu", "dthu", "dt", "tien", "don", "lan", "luot", "sl", "ban", "mua", "chi", "tieu", "nhap",
    "xuat", "ton", "no", "tra", "huy", "gia", "von", "lai", "loi", "tong", "phi", "coc", "goi",
    "order", "giao",
    "ly", "chai", "cai", "chiec", "kg", "lit", "suat", "to", "dia", "thung", "cay", "met", "cuon", "tui",
    "sop", "quen",
}
MEASURE_PAIRS = {"doanh thu", "doanh so", "so luong", "so don", "so lan", "so tien", "so khach", "so ngay",
                 "so luot", "so ly", "so mon", "so hang", "ton kho", "trong kho", "nhap kho", "ty le", "ti le",
                 "ty trong", "ti trong", "phan tram", "trung binh", "gia tri", "thanh toan", "chuyen khoan",
                 "tien mat", "tich luy", "bao hanh", "sua chua", "trung thanh", "cham chi", "ua chuong",
                 "dong khach", "pho bien", "thuong xuyen", "chiet khau", "lam viec", "lam nhieu", "diem thuong", "tich diem"}
NHAT = "nhat"
# A ranking of time slots ("khách đông nhất vào mấy giờ", "ngày nào ... nhất") ranks by how
# much happened in each: always a measure
TIME_SLOT = re.compile(r"\b(?:may gio|gio nao|khung gio|ngay nao|hom nao|bua nao|thu may|thu nao|tuan nao|"
                       r"thang nao|nam nao|buoi nao|ca nao)\b")


def _subject(words: list[str], i: int) -> bool:
    return words[i] in SUBJECTS or (i > 0 and f"{words[i - 1]} {words[i]}" in SUBJECT_PAIRS)


def criterion(question: str) -> Optional[list[str]]:
    """The words a ranking question ranks by: between the ranked thing and "nhất"; None when it ranks nothing."""
    words = fold_tokens(question)
    if NHAT not in words:
        return None
    end = words.index(NHAT)
    start = max((i for i in range(end) if _subject(words, i)), default=-1)
    return [w for w in words[start + 1:end] if w not in FILLER]


def measured(words: list[str]) -> bool:
    """Some word or pair of words of the question names a measure."""
    pairs = {f"{a} {b}" for a, b in zip(words, words[1:])}
    return any(w in MEASURES for w in words) or bool(pairs & MEASURE_PAIRS)


def unmeasured(question: str) -> Optional[str]:
    """The criterion of a ranking question when no measurable word is in it or anywhere else in the question."""
    words = criterion(question)
    folded = fold_tokens(question)
    if not words or measured(folded) or TIME_SLOT.search(" ".join(folded)):
        return None
    return " ".join(words)
