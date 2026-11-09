"""Synthetic questions for rulebook families the train questions lack, with computed answers.

The train questions cover one set of question shapes; the test shops ask
others the rulebook also defines ("bán được bao nhiêu lon" §3, "giờ cao điểm" §3, "tháng nào
cao nhất", "từ đầu năm tới chừ", "mấy đơn tiền hàng từ X trở lên", Tết §2 ...). This script
writes such questions for the train shops, in the format of train/questions.jsonl and
train/answers.jsonl, split by shop like the labeled split (train / validation /
internal_test), so the train part can teach a model and the held-out parts measure it.

Answers come from each shop's sales context (engine/plan_context.py) by the rulebook's
definitions; a question whose answer is a tie (two items with the same count) is skipped.
Wording varies: several templates per family, month and money written several ways, and
part of the questions without marks or with chat short forms.

    python training_code/data_generation/synth_questions.py --per-family 2          # write .cache/datamate_lab/synth/<split>/
    python training_code/data_generation/synth_questions.py --check                  # generator vs real train answers
Output goes under .cache/ and is never committed.
"""

from __future__ import annotations

import argparse
import calendar
import json
import random
import re
import sys
import unicodedata
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Callable, Optional

ROOT = Path(__file__).resolve().parents[2]
for _path in (ROOT / "src", ROOT / "training_code"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import pandas as pd  # noqa: E402

from datamate.engine.plan_context import build_sales_context, customer_display, product_key  # noqa: E402
from datamate.evaluation.runs import LabConfig, split_by_shop  # noqa: E402
from datamate.ingest.canonical_views import name_key  # noqa: E402
from datamate.ingest.workspace import get_lab_workspace  # noqa: E402
from datamate.paths import RUNS_DIR, TRAIN_DIR  # noqa: E402
from datamate.runlog import logged_run  # noqa: E402

OUT_DIR = RUNS_DIR / "synth"
SPLIT_RUN = RUNS_DIR / "p0"  # the labeled split every lab run uses (same seed)
FEE = "phi phuc vu"


# --- wording -------------------------------------------------------------------------------------

def no_marks(text: str) -> str:
    text = unicodedata.normalize("NFD", text).replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in text if unicodedata.category(c) != "Mn")


SHORT = [(r"\bdoanh thu\b", ["dthu", "doanh thu", "DT"]), (r"\bbao nhiêu\b", ["bnhiu", "bn", "bao nhiêu", "nhiêu"]),
         (r"\bđơn\b", ["đơn", "đh", "đơn"]), (r"\bkhông\b", ["ko", "hông", "không"]), (r"\bđược\b", ["đc", "được", "dc"]),
         (r"\bhôm nay\b", ["hnay", "hôm nay", "bữa nay"]), (r"\bvậy\b", ["z", "vậy", "zậy"]), (r"\btiệm\b", ["tiệm", "quán", "shop mình"])]
TAILS = ["", "", "", " vậy?", " z ha", " nha", " ạ?", " rứa?", " thế?"]


def chat(text: str, rng: random.Random, marks: bool = False) -> str:
    """Owner's chat: short forms, a tail, sometimes no marks at all (`marks`: keep them)."""
    if rng.random() < 0.5:
        for pattern, forms in SHORT:
            if rng.random() < 0.5:
                text = re.sub(pattern, lambda _: rng.choice(forms), text)
    text = text.rstrip("?").rstrip() + rng.choice(TAILS)
    if not text.endswith(("?", "a", "nha", "z ha")):
        text += "?"
    return no_marks(text) if rng.random() < 0.3 and not marks else text


def month_text(y: int, m: int, rng: random.Random, today: date) -> str:
    forms = [f"tháng {m}/{y}", f"th{m}/{y}", f"T{m}/{y}", f"{m}/{y}", f"tháng {m} năm {y}", f"{m:02d}/{y}", f"th {m}/{str(y)[2:]}"]
    previous = (today.replace(day=1) - timedelta(days=1))
    if (y, m) == (previous.year, previous.month):
        forms += ["tháng trước", "tháng rồi"]
    return rng.choice(forms)


def money_text(x: int, rng: random.Random) -> str:
    millions = x / 1_000_000
    forms = [f"{x:,}".replace(",", ".") + "đ", f"{x:,}".replace(",", ".") + " đồng"]
    if x % 1000 == 0:
        forms.append(f"{x // 1000}k")
    if millions >= 1 and x % 100_000 == 0:
        whole, rest = divmod(x // 100_000, 10)
        forms += [f"{whole}tr{rest}" if rest else f"{whole}tr", f"{str(millions).rstrip('0').rstrip('.').replace('.', ',')} triệu"]
        if not rest:
            forms.append(f"{whole} củ")
    return rng.choice(forms)


def month_span(y: int, m: int) -> tuple[date, date]:
    return date(y, m, 1), date(y, m, calendar.monthrange(y, m)[1])


def prev_month(y: int, m: int) -> tuple[int, int]:
    return (y - 1, 12) if m == 1 else (y, m - 1)


def r2(x: float) -> float:
    return float(f"{x + (1e-9 if x >= 0 else -1e-9):.2f}")


def money(x: float) -> int:
    return int(x + 0.5) if x >= 0 else -int(-x + 0.5)


def number(x: float) -> Any:
    return int(round(x)) if abs(x - round(x)) < 1e-9 else r2(x)


# --- one shop's data -------------------------------------------------------------------------------

class Shop:
    def __init__(self, shop: str):
        self.id = shop
        self.ctx = build_sales_context(get_lab_workspace(shop, is_test=False))
        lines = self.ctx.lines.copy()
        lines["d"] = pd.to_datetime(lines["day"], errors="coerce")
        self.lines = lines.dropna(subset=["d"])
        self.start = self.lines["d"].min().date()
        self.end = pd.Timestamp(self.ctx.data_end).date() if self.ctx.data_end else self.lines["d"].max().date()
        orders = self.lines.groupby("order_id").agg(d=("d", "first"), valid=("order_valid", "first"),
                                                    cancelled=("order_cancelled", "first"), customer=("customer_key", "first"),
                                                    hour=("hour", "first"))
        self.orders = orders
        goods = self.lines[~self.lines["is_service_fee"] & (self.lines["product"].astype(str).str.strip() != "")]
        bu = {k: name_key(v) for k, v in self.ctx.views.base_units.items() if v} if self.ctx.views.base_units else {}
        plain = goods[(goods["qty"] == goods["base_qty"]) & (goods["unit"] != "")]
        seen = plain.groupby("product_key")["unit"].agg(lambda s: name_key(s.value_counts().index[0])).to_dict()
        self.base_unit = {k: bu.get(name_key(self.ctx.product_names.get(k, k))) or seen.get(k) for k in goods["product_key"].unique()}
        self.spellings = goods.groupby("product_key")["product"].agg(lambda s: sorted(set(s))).to_dict()

    def window(self, a: date, b: date, valid: bool = True) -> pd.DataFrame:
        x = self.lines[(self.lines["d"] >= pd.Timestamp(a)) & (self.lines["d"] <= pd.Timestamp(b))]
        return x[x["order_valid"]] if valid else x

    def goods(self, a: date, b: date) -> pd.DataFrame:
        """Lines of items (§3): no service fee, and a shop that writes no item names has none."""
        x = self.window(a, b)
        return x[~x["is_service_fee"] & (x["product"].astype(str).str.strip() != "")]

    def revenue(self, a: date, b: date) -> float:
        return float(self.window(a, b)["amount"].sum())

    def name(self, key: str) -> str:
        return self.ctx.product_names.get(key, key)

    def item_alias(self, key: str) -> list[str]:
        out = list(self.spellings.get(key, []))
        if key in self.ctx.product_codes:
            out.append(str(self.ctx.product_codes[key]))
        return out

    def customer(self, key: str) -> tuple[str, list[str]]:
        names = self.lines.loc[self.lines["customer_key"] == key, "customer_name"].dropna().astype(str).unique().tolist()
        return customer_display(self.ctx, key), names + [str(key)]

    def has_customers(self) -> bool:
        return self.lines["customer_key"].notna().mean() > 0.2

    def has_hours(self) -> bool:
        return self.lines["hour"].notna().mean() > 0.8

    def months(self, today: date) -> list[tuple[int, int]]:
        """Whole months inside the data and before today's month."""
        out, (y, m) = [], (self.start.year, self.start.month)
        while date(y, m, 1) < today.replace(day=1):
            a, b = month_span(y, m)
            if a >= self.start and b <= self.end:
                out.append((y, m))
            y, m = (y + 1, 1) if m == 12 else (y, m + 1)
        return out


def best(series: pd.Series, largest: bool = True) -> Optional[Any]:
    """The top key, or None when the top is a tie (the answer would hang on the tie rule)."""
    if series.empty:
        return None
    s = series.sort_values(ascending=not largest)
    if len(s) > 1 and s.iloc[0] == s.iloc[1]:
        return None
    return s.index[0]


def top_k(series: pd.Series, k: int) -> Optional[list[Any]]:
    s = series.sort_values(ascending=False)
    if len(s) < k or (len(s) > k and s.iloc[k - 1] == s.iloc[k]) or s.iloc[:k].duplicated().any():
        return None
    return list(s.index[:k])


# --- families: (shop, rng, today) -> (question text, answer) or None ---------------------------------

Family = Callable[[Shop, random.Random, date], Optional[tuple[str, dict[str, Any]]]]
FAMILIES: dict[str, Family] = {}


def family(name: str):
    def register(fn: Family) -> Family:
        FAMILIES[name] = fn
        return fn
    return register


def pick_month(shop: Shop, rng: random.Random, today: date) -> Optional[tuple[int, int]]:
    months = shop.months(today)
    return rng.choice(months[-14:]) if months else None


@family("unit_total")
def _unit_total(shop, rng, today):
    """§3: bán được bao nhiêu <đơn vị> = base quantity of the items whose base unit it is."""
    if rng.random() < 0.5:
        ym = pick_month(shop, rng, today)
        if ym is None:
            return None
        (a, b), when = month_span(*ym), month_text(*ym, rng, today)
    else:
        n = rng.choice([7, 14, 30])
        a, b, when = today - timedelta(days=n - 1), today, f"{n} ngày gần nhất"
    goods = shop.goods(a, b)
    units = Counter(u for k, u in shop.base_unit.items() if u)
    usable = [u for u, c in units.items() if c >= 2 and u not in ("cai",)] or [u for u in units]
    if not usable:
        return None
    unit = rng.choice(sorted(usable))
    keys = [k for k, u in shop.base_unit.items() if u == unit]
    value = goods[goods["product_key"].isin(keys)]["base_qty"].sum()
    if value <= 0:
        return None
    spoken = next((u for u in shop.lines["unit"].unique() if name_key(u) == unit), unit)
    text = rng.choice([f"{when} bán được bao nhiêu {spoken}?", f"{when} tiệm bán ra tổng cộng mấy {spoken}, tính mọi mặt hàng?",
                       f"{when.capitalize()} tất cả bán được bao nhiêu {spoken}?"])
    return text, {"type": "number", "answer": number(value)}


def three_months(shop, rng, today):
    months = shop.months(today)
    if len(months) < 3:
        return None
    i = rng.randrange(max(1, len(months) - 14), len(months) - 1) if len(months) > 3 else 1
    i = min(max(i, 1), len(months) - 2)
    picked = months[i - 1:i + 2]
    values = [shop.revenue(*month_span(*ym)) for ym in picked]
    return picked, values


@family("month_argmax")
def _month_argmax(shop, rng, today):
    got = three_months(shop, rng, today)
    if not got:
        return None
    picked, values = got
    hi = rng.random() < 0.75
    pick = (max if hi else min)(range(3), key=lambda i: values[i])
    if len(set(values)) < 3:
        return None
    ms = [month_text(*ym, rng, today) for ym in picked]
    word = rng.choice(["cao nhất", "nhiều tiền nhất", "bán được nhiều tiền nhất"]) if hi else rng.choice(["thấp nhất", "ít tiền nhất"])
    # "tháng nào cao nhất" alone names no measure; the question says what is highest
    named = word if "tiền" in word else f"doanh thu {word}"
    text = rng.choice([f"Trong 3 tháng {ms[0]}, {ms[1]}, {ms[2]}, tháng nào doanh thu {word}?",
                       f"Từ {ms[0]} đến {ms[2]}, tháng nào {named}?", f"So sánh {ms[0]}, {ms[1]} và {ms[2]} xem tháng nào {named}"])
    y, m = picked[pick]
    return text, {"type": "date", "answer": f"{y:04d}-{m:02d}"}


@family("month_list")
def _month_list(shop, rng, today):
    got = three_months(shop, rng, today)
    if not got:
        return None
    picked, values = got
    ms = [month_text(*ym, rng, today) for ym in picked]
    text = rng.choice([f"Doanh thu {ms[0]}, {ms[1]}, {ms[2]} lần lượt là bao nhiêu?", f"Cho xin doanh thu từng tháng {ms[0]}, {ms[1]}, {ms[2]}",
                       f"Doanh thu 3 tháng từ {ms[0]} tới {ms[2]}, mỗi tháng bao nhiêu, theo thứ tự thời gian?"])
    return text, {"type": "list", "answer": [money(v) for v in values]}


@family("month_increasing")
def _month_increasing(shop, rng, today):
    got = three_months(shop, rng, today)
    if not got:
        return None
    picked, values = got
    ms = [month_text(*ym, rng, today) for ym in picked]
    text = rng.choice([f"Doanh thu {ms[0]}, {ms[1]}, {ms[2]} có tăng liên tục không?",
                       f"Từ {ms[0]} đến {ms[2]}, doanh thu tháng sau có luôn cao hơn tháng trước không?"])
    return text, {"type": "boolean", "answer": bool(values[0] < values[1] < values[2])}


@family("peak_hour")
def _peak_hour(shop, rng, today):
    if not shop.has_hours():
        return None
    ym = pick_month(shop, rng, today)
    if ym is None:
        return None
    o = shop.orders[(shop.orders["d"] >= pd.Timestamp(month_span(*ym)[0])) & (shop.orders["d"] <= pd.Timestamp(month_span(*ym)[1])) & shop.orders["valid"]]
    h = best(o["hour"].dropna().astype(float).map(int).value_counts())
    if h is None:
        return None
    when = month_text(*ym, rng, today)
    text = rng.choice([f"{when} giờ cao điểm của tiệm là mấy giờ?", f"Trong {when}, khung giờ nào đông đơn nhất?", f"{when} khách đông nhất vào mấy giờ?"])
    return text, {"type": "number", "answer": int(h)}


@family("best_day")
def _best_day(shop, rng, today):
    ym = pick_month(shop, rng, today)
    if ym is None:
        return None
    x = shop.window(*month_span(*ym))
    by_orders = rng.random() < 0.4
    s = x.groupby("d")["order_id"].nunique() if by_orders else x.groupby("d")["amount"].sum()
    d = best(s)
    if d is None:
        return None
    when = month_text(*ym, rng, today)
    text = (rng.choice([f"{when} ngày nào đắt khách nhất?", f"Ngày nào trong {when} có nhiều đơn nhất?"]) if by_orders else
            rng.choice([f"{when} ngày nào bán được nhiều tiền nhất?", f"Trong {when}, bữa nào doanh thu cao nhất?", f"{when} hôm nào tiệm thu nhiều tiền nhất?"]))
    return text, {"type": "date", "answer": d.strftime("%Y-%m-%d")}


@family("orders_over")
def _orders_over(shop, rng, today):
    ym = pick_month(shop, rng, today)
    if ym is None:
        return None
    x = shop.window(*month_span(*ym))
    per = x.groupby("order_id")["amount"].sum()
    if per.empty:
        return None
    step = 10_000 if per.median() < 1_000_000 else 100_000
    threshold = max(step, int(per.quantile(rng.choice([0.5, 0.75, 0.9])) // step * step))
    when = month_text(*ym, rng, today)
    text = rng.choice([f"{when} có bao nhiêu đơn tiền hàng từ {money_text(threshold, rng)} trở lên?",
                       f"Đếm giùm {when} có mấy đơn doanh thu từ {money_text(threshold, rng)} trở lên"])
    return text, {"type": "number", "answer": int((per >= threshold).sum())}


@family("days_over")
def _days_over(shop, rng, today):
    ym = pick_month(shop, rng, today)
    if ym is None:
        return None
    per = shop.window(*month_span(*ym)).groupby("d")["amount"].sum()
    if per.empty:
        return None
    threshold = max(1_000_000, int(per.quantile(rng.choice([0.5, 0.75])) // 1_000_000 * 1_000_000))
    when = month_text(*ym, rng, today)
    text = rng.choice([f"{when} có mấy ngày doanh thu từ {money_text(threshold, rng)} trở lên?",
                       f"{when} có bao nhiêu bữa tiệm bán được từ {money_text(threshold, rng)} trở lên?"])
    return text, {"type": "number", "answer": int((per >= threshold).sum())}


@family("unsold")
def _unsold(shop, rng, today):
    """Items of the shop's list (its stock list, else every item its sales name) that no valid
    order of the window has. The train answers count this way, "vẫn đang bán" written or not
    (13 of 13 train questions); counting only items sold before the window disagrees with them."""
    n = rng.choice([7, 14, 30])
    a = today - timedelta(days=n - 1)
    listed = shop.ctx.views.stock_products()
    if listed:
        before = {re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", no_marks(str(p)).lower())).strip() for p in listed if str(p).strip()}
    else:
        before = set(shop.lines.loc[~shop.lines["is_service_fee"] & (shop.lines["product"].astype(str).str.strip() != ""), "product_key"])
    inside = set(shop.goods(a, today)["product_key"])
    if not before:
        return None
    text = rng.choice([f"{n} ngày gần nhất có bao nhiêu mặt hàng không bán được cái nào?",
                       f"{n} ngày gần nhất có mấy mặt hàng ế, không ai mua?"])
    return text, {"type": "number", "answer": len(before - inside)}


@family("items_in_orders")
def _items_in_orders(shop, rng, today):
    ym = pick_month(shop, rng, today)
    if ym is None:
        return None
    per = shop.goods(*month_span(*ym)).groupby("product_key")["order_id"].nunique()
    if per.empty:
        return None
    n = max(2, int(per.quantile(rng.choice([0.5, 0.7, 0.85]))))
    when = month_text(*ym, rng, today)
    text = rng.choice([f"{when} có bao nhiêu mặt hàng có mặt trong ít nhất {n} đơn?",
                       f"{when} có mấy món nằm trong từ {n} đơn khác nhau trở lên?"])
    return text, {"type": "number", "answer": int((per >= n).sum())}


@family("year_to_date")
def _year_to_date(shop, rng, today):
    a = max(date(today.year, 1, 1), shop.start)
    if (today - a).days < 20:
        return None
    count = rng.random() < 0.5
    lead = rng.choice(["Từ đầu năm đến hết hôm nay", "Đầu năm tới chừ", "Từ 1/1 tới nay", "Năm nay tính tới hôm nay", "Từ đầu năm tới giờ"])
    if count:
        value = shop.window(a, today)["order_id"].nunique()
        return f"{lead} tiệm có bao nhiêu đơn?", {"type": "number", "answer": int(value)}
    return f"{lead} doanh thu được bao nhiêu?", {"type": "number", "answer": money(shop.revenue(a, today))}


@family("month_to_date_change")
def _month_to_date_change(shop, rng, today):
    if today.day < 5:
        return None
    a = today.replace(day=1)
    pa = (a - timedelta(days=1)).replace(day=1)
    pb = pa.replace(day=min(today.day, calendar.monthrange(pa.year, pa.month)[1]))
    if pa < shop.start:
        return None
    old, cur = shop.revenue(pa, pb), shop.revenue(a, today)
    if not old:
        return None
    text = rng.choice(["Từ đầu tháng này đến hết hôm nay, doanh thu tăng hay giảm bao nhiêu % so với cùng kỳ tháng trước?",
                       "Doanh thu tháng này so với cùng số ngày đầu tháng trước hơn hay kém mấy phần trăm?",
                       "Tháng này tới giờ dthu so với cùng kỳ tháng rồi thay đổi bao nhiêu %?"])
    return text, {"type": "percent", "answer": r2((cur - old) / old * 100)}


@family("month_change")
def _month_change(shop, rng, today):
    ym = pick_month(shop, rng, today)
    if ym is None:
        return None
    yoy = rng.random() < 0.4
    base = (ym[0] - 1, ym[1]) if yoy else prev_month(*ym)
    if month_span(*base)[0] < shop.start:
        return None
    old, cur = shop.revenue(*month_span(*base)), shop.revenue(*month_span(*ym))
    if not old:
        return None
    when = month_text(*ym, rng, today)
    if yoy:
        text = rng.choice([f"Doanh thu {when} so với cùng tháng năm trước tăng hay giảm bao nhiêu %?",
                           f"So với {month_text(*base, rng, today)}, doanh thu {when} tăng trưởng mấy %?"])
    else:
        text = rng.choice([f"Doanh thu {when} so với tháng liền trước tăng giảm bao nhiêu %?",
                           f"{when} doanh thu lên hay xuống mấy % so với tháng trước đó?"])
    return text, {"type": "percent", "answer": r2((cur - old) / old * 100)}


def tet_window(year: int) -> Optional[tuple[date, date]]:
    cal = TET_CAL
    try:
        a = cal[(cal.lunar_year == year - 1) & (cal.lunar_month == 12) & (cal.lunar_day == 23) & ~cal.leap].date.iloc[0]
        b = cal[(cal.lunar_year == year) & (cal.lunar_month == 1) & (cal.lunar_day == 10) & ~cal.leap].date.iloc[0]
    except IndexError:
        return None
    return pd.Timestamp(a).date(), pd.Timestamp(b).date()


@family("tet")
def _tet(shop, rng, today):
    years = [y for y in range(shop.start.year, today.year + 1) if (w := tet_window(y)) and w[0] >= shop.start + timedelta(days=30) and w[1] < today]
    if not years:
        return None
    y = rng.choice(years)
    a, b = tet_window(y)
    n = (b - a).days + 1
    cur, old = shop.revenue(a, b), shop.revenue(a - timedelta(days=n), a - timedelta(days=1))
    if rng.random() < 0.5 or not old:
        return rng.choice([f"Dịp Tết {y} doanh thu bao nhiêu?", f"Tết âm lịch {y} tiệm bán được bao nhiêu tiền?"]), {"type": "number", "answer": money(cur)}
    text = rng.choice([f"Doanh thu dịp Tết {y} hơn hay kém {n} ngày trước Tết bao nhiêu %?", f"So với trước Tết, doanh thu Tết {y} thay đổi mấy %?"])
    return text, {"type": "percent", "answer": r2((cur - old) / old * 100)}


def _customers_in(shop, ym):
    x = shop.window(*month_span(*ym))
    return x[x["customer_key"].notna() & (x["customer_key"].astype(str) != "")]


@family("customer_rank")
def _customer_rank(shop, rng, today):
    if not shop.has_customers():
        return None
    ym = pick_month(shop, rng, today)
    if ym is None:
        return None
    x, when = _customers_in(shop, ym), month_text(*ym, rng, today)
    kind = rng.choice(["most_orders", "top_revenue", "loyal", "sop"])
    if kind == "most_orders":
        key = best(x.groupby("customer_key")["order_id"].nunique())
        text = rng.choice([f"{when} khách nào mua nhiều đơn nhất?", f"Ai là khách có số đơn nhiều nhất {when}?"])
    elif kind == "loyal":
        key = best(x.groupby("customer_key")["d"].nunique())
        text = rng.choice([f"Khách trung thành nhất {when} là ai?", f"{when} khách nào ghé mua nhiều ngày nhất?"])
    elif kind == "sop":
        orders = x.groupby("customer_key")["order_id"].nunique()
        aov = (x.groupby("customer_key")["amount"].sum() / orders)[orders >= 3]
        key = best(aov)
        text = rng.choice([f"Khách sộp nhất {when} là ai?", f"{when} khách nào sộp nhất?"])
    else:
        k = rng.choice([1, 3, 5])
        s = x.groupby("customer_key")["amount"].sum()
        if k == 1:
            key = best(s)
            text = rng.choice([f"{when} khách nào chi nhiều tiền nhất?", f"Khách mua nhiều tiền nhất {when} là ai?"])
        else:
            keys = top_k(s, k)
            if keys is None:
                return None
            shown = [shop.customer(c) for c in keys]
            text = rng.choice([f"{when} {k} khách mua nhiều tiền nhất là ai?", f"Top {k} khách chi nhiều tiền nhất {when}?"])
            return text, {"type": "list", "answer": [n for n, _ in shown], "alias": [a for _, a in shown]}
    if key is None:
        return None
    shown, alias = shop.customer(key)
    return text, {"type": "string", "answer": shown, "alias": alias}


@family("customer_count")
def _customer_count(shop, rng, today):
    if not shop.has_customers():
        return None
    ym = pick_month(shop, rng, today)
    if ym is None:
        return None
    x, when = _customers_in(shop, ym), month_text(*ym, rng, today)
    per = x.groupby("customer_key")["order_id"].nunique()
    if per.empty:
        return None
    n = max(2, int(per.quantile(rng.choice([0.6, 0.8]))))
    if rng.random() < 0.5:
        text = rng.choice([f"{when} có bao nhiêu khách mua từ {n} đơn trở lên?", f"{when} mấy khách mua ít nhất {n} đơn?"])
        return text, {"type": "number", "answer": int((per >= n).sum())}
    text = rng.choice([f"Trong các khách có mua {when}, khách mua từ {n} đơn trở lên chiếm bao nhiêu %?",
                       f"{when} khách có từ {n} đơn trở lên chiếm mấy % tổng số khách mua?"])
    return text, {"type": "percent", "answer": r2((per >= n).sum() / len(per) * 100)}


@family("item_rank")
def _item_rank(shop, rng, today):
    ym = pick_month(shop, rng, today)
    if ym is None:
        return None
    g, when = shop.goods(*month_span(*ym)), month_text(*ym, rng, today)
    kind = rng.choice(["best_seller", "favourite", "top_k", "top_revenue"])
    if kind == "top_k":
        k = rng.choice([3, 5])
        keys = top_k(g.groupby("product_key")["base_qty"].sum(), k)
        if keys is None:
            return None
        text = rng.choice([f"{when} {k} mặt hàng bán chạy nhất là gì?", f"Top {k} món bán chạy nhất {when}?", f"Liệt kê {k} sản phẩm bán chạy nhất {when}."])
        return text, {"type": "list", "answer": [shop.name(k_) for k_ in keys], "alias": [shop.item_alias(k_) for k_ in keys]}
    if kind == "best_seller":
        key = best(g.groupby("product_key")["base_qty"].sum())
        text = rng.choice([f"{when} mặt hàng nào bán chạy nhất?", f"Món nào bán được nhiều nhất {when}?"])
    elif kind == "favourite":
        key = best(g.groupby("product_key")["order_id"].nunique())
        text = rng.choice([f"{when} mặt hàng nào được khách ưa chuộng nhất?", f"Món nào có mặt trong nhiều đơn nhất {when}?"])
    else:
        key = best(g.groupby("product_key")["amount"].sum())
        text = rng.choice([f"{when} mặt hàng nào thu về nhiều tiền nhất?", f"Món nào có doanh thu cao nhất {when}?"])
    if key is None:
        return None
    return text, {"type": "string", "answer": shop.name(key), "alias": shop.item_alias(key)}


@family("item_base_quantity")
def _item_base_quantity(shop, rng, today):
    """An item also sold in a larger unit, asked in its base unit (§10 conversions)."""
    ym = pick_month(shop, rng, today)
    if ym is None:
        return None
    g = shop.goods(*month_span(*ym))
    mixed = g[g["base_qty"] != g["qty"]]["product_key"].unique().tolist()
    pool = mixed or g["product_key"].unique().tolist()
    if not pool:
        return None
    key = rng.choice(sorted(pool))
    unit = shop.base_unit.get(key)
    if not unit:
        return None
    spoken = next((u for u in shop.lines["unit"].unique() if name_key(u) == unit), unit)
    value = g[g["product_key"] == key]["base_qty"].sum()
    when = month_text(*ym, rng, today)
    text = rng.choice([f"{when} bán ra bao nhiêu {spoken} {shop.name(key)}?", f"{shop.name(key)} {when} bán được tổng bao nhiêu {spoken}?"])
    return text, {"type": "number", "answer": number(value)}


MONTH_WORDS = {1: "một", 2: "hai", 3: "ba", 4: "tư", 5: "năm", 6: "sáu", 7: "bảy", 8: "tám", 9: "chín", 10: "mười", 11: "mười một", 12: "mười hai"}


@family("cancelled_month_word")
def _cancelled_month_word(shop, rng, today):
    """"Tháng ba" without a year: this year's when not after today, else last year's (§2)."""
    m = rng.randrange(1, 13)
    y = today.year if date(today.year, m, 1) <= today else today.year - 1  # §2: not after today -> this year
    a, b = month_span(y, m)
    b = min(b, today)  # this month so far
    if a < shop.start:
        return None
    every = shop.window(a, b, valid=False).groupby("order_id")["order_cancelled"].first()
    text = rng.choice([f"Tháng {MONTH_WORDS[m]} tiệm có bao nhiêu đơn bị huỷ?", f"Tháng {MONTH_WORDS[m]} có mấy đơn huỷ?"])
    return text, {"type": "number", "answer": int(every.sum())}


@family("average_order")
def _average_order(shop, rng, today):
    ym = pick_month(shop, rng, today)
    if ym is None:
        return None
    x = shop.window(*month_span(*ym))
    n = x["order_id"].nunique()
    if not n:
        return None
    when = month_text(*ym, rng, today)
    text = rng.choice([f"Bình quân mỗi đơn {when} bao nhiêu tiền?", f"{when} trung bình một đơn mang về bao nhiêu doanh thu?"])
    return text, {"type": "number", "answer": money(x["amount"].sum() / n)}


TET_CAL = None
# Families whose generated answer may differ from the organisers' reading: kept for
# measuring, left out of what is learned from (trust, training). "mặt hàng ế" still
# differs from P0 on a few questions P0's train-confirmed reading answers otherwise.
UNCERTAIN_FAMILIES = {"unsold"}
# "tháng sáu" without marks reads "tháng sau" (next month): month words keep their marks
KEEP_MARKS = {"cancelled_month_word"}


def load_calendar() -> None:
    global TET_CAL
    cal = pd.read_csv(TRAIN_DIR / "calendar.csv")
    cal["leap"] = cal["lunar_leap"].astype(str).str.lower() == "true"
    TET_CAL = cal


# --- writing ---------------------------------------------------------------------------------------

def splits() -> dict[str, list[str]]:
    manifest = split_by_shop(LabConfig(root=ROOT, run_dir=SPLIT_RUN))
    return {"train": manifest["train_businesses"], "validation": manifest["val_businesses"],
            "internal_test": manifest["internal_test_businesses"]}


def generate(shop_id: str, per_family: int, seed: int) -> list[tuple[dict[str, Any], dict[str, Any], str]]:
    shop = Shop(shop_id)
    rng = random.Random(f"{seed}-{shop_id}")
    out, seen = [], set()
    for name, fn in FAMILIES.items():
        made, tries = 0, 0
        while made < per_family and tries < per_family * 6:
            tries += 1
            today = shop.end - timedelta(days=rng.randrange(0, 60))
            try:
                got = fn(shop, rng, today)
            except Exception as error:  # noqa: BLE001 - a family that does not fit this shop's data
                print(f"  {shop_id} {name}: {type(error).__name__}: {error}")
                break
            if got is None:
                continue
            text, answer = got
            text = chat(text, rng, marks=name in KEEP_MARKS)
            if (text, today) in seen:
                continue
            seen.add((text, today))
            qid = f"syn_{shop_id}_{name}_{made}"
            out.append(({"id": qid, "business_id": shop_id, "question": text, "as_of_date": today.isoformat()},
                        {"id": qid, **answer}, name))
            made += 1
    return out


def write(split: str, rows: list[tuple[dict[str, Any], dict[str, Any], str]]) -> Path:
    folder = OUT_DIR / split
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "questions.jsonl").open("w", encoding="utf-8") as q, (folder / "answers.jsonl").open("w", encoding="utf-8") as a, \
            (folder / "families.jsonl").open("w", encoding="utf-8") as f:
        for question, answer, name in rows:
            q.write(json.dumps(question, ensure_ascii=False) + "\n")
            a.write(json.dumps(answer, ensure_ascii=False, default=str) + "\n")
            f.write(json.dumps({"id": question["id"], "family": name}) + "\n")
    return folder


def read_split(split: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, str]]:
    folder = OUT_DIR / split
    read = lambda name: [json.loads(l) for l in (folder / name).open(encoding="utf-8")]
    return read("questions.jsonl"), read("answers.jsonl"), {r["id"]: r["family"] for r in read("families.jsonl")}


def evaluate_p0(split: str) -> None:
    """P0 alone on a synthetic split, by family; records under OUT_DIR/<split>/p0_records.jsonl."""
    from datamate.evaluation.runs import evaluate_planner
    questions, truths, families = read_split(split)
    config = LabConfig(root=ROOT, run_dir=OUT_DIR / split / "p0_run")
    result = evaluate_planner(config, questions, truths, use_view_solvers=True, normalize_questions=True)
    table: dict[str, Counter] = {}
    with (OUT_DIR / split / "p0_records.jsonl").open("w", encoding="utf-8") as stream:
        for record in result["records"]:
            table.setdefault(families[record["id"]], Counter())[record["status"]] += 1
            stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    print(split, "P0", result["metrics"]["PA"], result["metrics"]["Correct"], result["metrics"]["Incorrect"])
    for name, c in sorted(table.items()):
        print(f"  {name:22s} correct {c['correct']:3d}  wrong {c['incorrect']:3d}  abstain {c['abstain']:3d}")


@logged_run("synth_questions")
def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--per-family", type=int, default=2)
    args.add_argument("--seed", type=int, default=7)
    args.add_argument("--shops", nargs="*")
    args.add_argument("--eval-p0", choices=["train", "validation", "internal_test"], help="score P0 on a written split")
    options = args.parse_args()
    load_calendar()
    if options.eval_p0:
        evaluate_p0(options.eval_p0)
        return
    for split, shops in splits().items():
        rows = []
        for shop in shops:
            if options.shops and shop not in options.shops:
                continue
            made = generate(shop, options.per_family, options.seed)
            print(f"{split} {shop}: {len(made)} questions")
            rows.extend(made)
        folder = write(split, rows)
        print(f"{split}: {len(rows)} -> {folder}", dict(Counter(name for _, _, name in rows)))


if __name__ == "__main__":
    main()
