"""Repair-shop questions (rulebook §6 "Sửa xe"), read from the question's words.

The parser has no measure for repair tickets, so a repair shop's question is answered
here when its words name one of the rules below. A shop counts as a repair shop when
its README describes a column of the work done ("các việc đã làm") and one of the
vehicle ("biển số", "dòng xe"); each sales line is one ticket (one vehicle visit).

* A warranty ticket is one whose notes say "bảo hành" (it is free): it is a visit
  (lượt xe) but not a paid ticket, and not a visit for the work it redoes.
* Average per ticket: paid tickets only. Average per weekday: visits on that weekday
  divided by the number of such weekdays in the period, days without tickets included.
* Warranty rate: warranty tickets in the period over paid tickets in the period.
* A job ("vá ruột", "nhớt láp" ...) counts once per paid ticket whose work names it;
  "nhớt" alone is engine oil, "ruột" alone is a new tube, not a patch.
* Regular vehicles: plates with two paid tickets or more in the period.
* Commission: the mechanic's percentage of the money of the tickets they did in the month.
"""

from __future__ import annotations

import re
from typing import Any, Optional

import pandas as pd

from datamate.engine_core.ingestion import strip_accents
from datamate.engine.plan_context import Period, PlanError, resolve_period
from datamate.question.normalizer import fold

PLATE = re.compile(r"\d{2}[a-z]{1,2}\d?-\d{3}\.?\d{2}")
WEEKDAYS = {"hai": 0, "2": 0, "ba": 1, "3": 1, "tu": 2, "4": 2, "nam": 3, "5": 3, "sau": 4, "6": 4, "bay": 5, "7": 5}
# question words -> words on the ticket (folded, one job of the "làm gì" cell)
JOBS = (
    (r"(?:dau|nhot) lap|nhot hop so", r"\blap\b|\bhop so\b"),
    (r"va (?:ruot|xe|lop)|\bva\b", r"(?<![a-z])va(?![a-z])"),
    (r"thay ruot|ruot moi", r"^(?:thay )?ruot(?: xe)?$"),
    (r"sua dien|lam dien", r"\b(?:sua|lam) dien\b"),
    (r"bugi|bu gi", r"\bbu ?gi\b"),
    (r"bo thang|ma phanh", r"\bbo(?: thang)?\b|\bma phanh\b"),
    (r"(?:ve sinh|vs|lam) noi", r"\bnoi\b"),
    (r"kim phun", r"\bkim phun\b"),
    (r"cu ?roa", r"\bcu ?roa\b"),
    (r"nhong|sen dia|nhong sen dia", r"\bnhong\b|\bnsd\b"),
    (r"loc gio", r"\bloc gio\b"),
    (r"nuoc (?:lam )?mat", r"\bnuoc (?:lam )?mat\b"),
    (r"bao duong", r"\bbao duong\b|\bbdtq\b|^bd$"),
    (r"thay nhot|nhot may|\bnhot\b", r"\bnhot\b(?!.*\b(?:lap|hop so)\b)|\bcastrol\b|\bmotul\b|\bshell\b"),
)


def _columns(readme: Any, sales: pd.DataFrame) -> tuple[Optional[str], Optional[str], Optional[str]]:
    work = vehicle = notes = None
    for section in getattr(readme, "sections", None) or []:
        for header, description in section.columns.items():
            column, text = strip_accents(header), description.lower()
            if column not in sales:
                continue
            if work is None and re.search(r"việc đã làm|các việc|làm gì", text):
                work = column
            elif vehicle is None and re.search(r"biển số|dòng xe", text):
                vehicle = column
            elif notes is None and re.search(r"^ghi chú", text):
                notes = column
    return work, vehicle, notes


def _tickets(ws: Any, readme: Any) -> Optional[pd.DataFrame]:
    sales = ws.tables.get("sales")
    if sales is None:
        return None
    work, vehicle, notes = _columns(readme, sales)
    if work is None or vehicle is None:
        return None
    tickets = pd.DataFrame({
        "day": pd.to_datetime(sales["_order_date"], errors="coerce"),
        "amount": pd.to_numeric(sales["_amount"], errors="coerce").fillna(0.0),
        "staff": (sales["_seller_name"].where(sales["_seller_name"].astype(str) != "", sales["_seller"])
                  if "_seller_name" in sales else sales.get("_seller", "")),
        "work": sales[work].fillna("").astype(str),
        "plate": sales[vehicle].map(lambda v: (PLATE.search(fold(str(v)).replace(" ", "")) or [None])[0]),
        "warranty": sales[notes].map(lambda v: "bao hanh" in fold(str(v))) if notes else False,
        "vehicle": sales[vehicle].fillna("").astype(str),
        "model": sales[vehicle].map(_model_of),
    }).dropna(subset=["day"])
    return tickets


def _period(question: str, as_of: str, engine: Any) -> Period:
    try:
        return resolve_period(engine, question, as_of)
    except Exception as error:  # noqa: BLE001 - a period the question does not give
        raise PlanError("period_missing") from error


def _within(tickets: pd.DataFrame, period: Period) -> pd.DataFrame:
    return tickets[(tickets["day"] >= period.start) & (tickets["day"] <= period.end)]


def _has_job(work: str, token_pattern: str) -> bool:
    jobs = [fold(part).strip() for part in re.split(r"[,+;/]", work)]
    return any(re.search(token_pattern, job) for job in jobs if job)


def _named_staff(text: str, tickets: pd.DataFrame) -> Optional[str]:
    """The mechanic a question names: the whole name, or "thợ <given name>" when one mechanic has it."""
    names = [n for n in tickets["staff"].dropna().astype(str).str.strip().unique() if n]
    for name in sorted(names, key=len, reverse=True):
        if re.search(rf"(?<![a-z]){re.escape(fold(name))}(?![a-z])", text):
            return name
    given = {}
    for name in names:
        given.setdefault(fold(name).split()[-1], []).append(name)
    found = re.search(r"\btho (?:a |anh |chi |c )?([a-z]+)\b", text)
    if found and len(given.get(found.group(1), [])) == 1:
        return given[found.group(1)][0]
    return None


# §6 Sửa xe: model names that differ only in case or a short form are one model
MODEL_ALIASES = {"ab": "air blade", "airblade": "air blade", "alpha": "wave alpha", "wave α": "wave alpha", "wave a": "wave alpha",
                 "ex": "exciter", "shmode": "sh mode", "rsx": "wave rsx", "vision 110": "vision", "future 125": "future",
                 "vario 125": "vario", "sirius fi": "sirius", "winner x": "winner"}


def _model_of(vehicle: Any) -> str:
    """The model written before the plate ("wave alpha 50K2-994.07" -> "wave alpha")."""
    text = re.sub(r"\s+", " ", str(vehicle).lower().replace("α", " α ")).strip()
    text = re.sub(r"\s*\b\d{2}[a-z]{1,2}\d?[- ]?[\d.]{4,7}\b.*$", "", text).strip()
    text = text.replace(" α", " α").replace("  ", " ")
    return MODEL_ALIASES.get(text, text)


def _model_answer(text: str, question: str, as_of: str, tickets: pd.DataFrame, engine: Any) -> Optional[tuple[str, Any]]:
    """Distinct vehicles of a model ("bao nhiêu chiếc SH Mode khác nhau") and the model earning the most."""
    if "model" not in tickets:
        return None
    known = {m for m in tickets["model"].dropna().unique() if m}
    asked = next((m for m in sorted(known, key=len, reverse=True) if re.search(rf"(?<![a-z]){re.escape(fold(m))}(?![a-z])", text)), None)
    if asked is None:
        asked = next((MODEL_ALIASES[a] for a in sorted(MODEL_ALIASES, key=len, reverse=True)
                      if re.search(rf"(?<![a-z]){re.escape(fold(a))}(?![a-z])", text)), None)
    if asked and re.search(r"\b(?:may|bao nhieu|bn|bnhiu)\b.*\b(?:chiec|xe)\b", text) and \
            re.search(r"khac nhau|moi xe tinh mot lan|chiec", text):
        within = _within(tickets, _period(question, as_of, engine))
        return "number", int(within[within["model"] == asked]["plate"].nunique())
    if re.search(r"\bdong xe (?:nao|mo|gi)\b", text) and re.search(r"\btien\b|doanh thu", text) and re.search(r"\bnhat\b", text):
        within = _within(tickets, _period(question, as_of, engine))
        money = within.groupby("model")["amount"].sum()
        if money.empty:
            return None
        best = sorted(money.index, key=lambda m: (-money[m], m))[0]
        return "string", within[within["model"] == best]["vehicle"].map(lambda v: re.sub(r"\s*\b\d{2}[A-Za-z]{1,2}\d?[- ]?[\d.]{4,7}\b.*$", "", str(v)).strip()).value_counts().index[0]
    return None


def _commissions(ws: Any, tickets: pd.DataFrame) -> Optional[pd.Series]:
    for table in ws.tables.values():
        rate = next((c for c in table.columns if re.search(r"hoa_hong", str(c))), None)
        name = next((c for c in table.columns if re.search(r"^ho_ten|^ten", str(c))), None)
        if rate and name:
            rates = dict(zip(table[name].astype(str).str.strip(), pd.to_numeric(table[rate], errors="coerce")))
            money = tickets.groupby("staff")["amount"].sum()
            return pd.Series({staff: value * rates[staff] / 100 for staff, value in money.items() if staff in rates})
    return None


def repair_answer(question: str, as_of: str, ws: Any, readme: Any, engine: Any) -> Optional[tuple[str, Any]]:
    """(answer type, value) for a repair-shop question these rules cover, or None."""
    text = fold(question)
    tickets = _tickets(ws, readme)
    if tickets is None:
        return None
    # "sửa được nhiêu lượt xe" asks how many too; "nhiều lượt xe nhất" asks who
    asks_count = re.search(r"\b(?:may|bao nhieu|bn|bnhiu|so)\b", text) or (
        re.search(r"\bnhieu (?:phieu|luot|xe|chiec)\b", text) and not re.search(r"\bnhat\b", text))
    if re.search(r"\b(?:hoa|hue) hong\b", text):  # "huê hồng" is the southern "hoa hồng"
        period = _period(question, as_of, engine)
        series = _commissions(ws, _within(tickets, period))
        if series is None or series.empty:
            return None
        series = series.map(lambda v: int(v + 0.5))
        named = _named_staff(text, tickets)
        if named is not None:
            return ("number", int(series[named])) if named in series else None
        ordered = sorted(series.index, key=lambda key: (-series[key], key))
        if re.search(r"\bbang\b|\btung tho\b|\bmoi tho\b|\bxep\b", text):
            return "table", {"columns": ["tho", "hoa_hong"], "rows": [[k, int(series[k])] for k in ordered]}
        return "string", ordered[0]
    models = _model_answer(text, question, as_of, tickets, engine)
    if models is not None:
        return models
    staff = _named_staff(text, tickets)
    if re.search(r"\btho\b", text) and re.search(r"\bcham chi nhat\b|\bsieng nang nhat\b", text):
        # §3 "chăm chỉ nhất": the mechanic with the most working days (days with a ticket)
        within = _within(tickets, _period(question, as_of, engine))
        within = within[within["staff"].astype(str).str.strip() != ""]
        days = within.groupby("staff")["day"].nunique()
        return ("string", sorted(days.index, key=lambda s: (-days[s], s))[0]) if len(days) else None
    asks_who = re.search(r"\btho\b", text) and re.search(r"\btho (?:nao|mo|gi)\b|\bai\b", text) \
        and re.search(r"\bnhieu\b.*\bnhat\b", text)
    money = re.search(r"\btien\b|\bdoanh thu\b|\bdthu\b", text)
    if staff or asks_who:
        # A mechanic's tickets (warranty visits included: each is a ticket they took) and their money.
        within = _within(tickets, _period(question, as_of, engine))
        if staff:
            done = within[within["staff"] == staff]
            if money:
                return "number", int(done["amount"].sum() + 0.5)
            if asks_count and re.search(r"\b(?:phieu|luot|xe)\b", text):
                return "number", int(len(done))
        elif money or re.search(r"\b(?:phieu|luot|xe)\b", text):
            within = within[within["staff"].astype(str).str.strip() != ""]
            by = within.groupby("staff")["amount"].sum() if money else within.groupby("staff").size()
            return ("string", sorted(by.index, key=lambda s: (-by[s], s))[0]) if len(by) else None
    weekday = re.search(r"\b(?:thu\s+(hai|ba|tu|nam|sau|bay|[2-7])|chu nhat)\b", text)
    if weekday and re.search(r"\btrung binh\b|\bbinh quan\b", text):
        period = _period(question, as_of, engine)
        target = 6 if weekday.group(0).startswith("chu") else WEEKDAYS[weekday.group(1)]
        days = pd.date_range(period.start, period.end)
        count = int((days.weekday == target).sum())
        if count == 0:
            return None
        visits = _within(tickets, period)
        value = len(visits[visits["day"].dt.weekday == target]) / count
        return "number", round(value + 1e-9, 2)
    # before warranty: "trừ các lượt bảo hành ra thì trung bình mỗi phiếu" asks the average
    if re.search(r"\b(?:binh quan|trung binh)\b", text) and re.search(r"\bphieu\b", text):
        period = _period(question, as_of, engine)
        paid = _within(tickets, period)
        paid = paid[~paid["warranty"]]
        if paid.empty:
            return None
        return "number", int(paid["amount"].sum() / len(paid) + 0.5)
    if re.search(r"\bbao hanh\b", text):
        period = _period(question, as_of, engine)
        within = _within(tickets, period)
        warranty, paid = int(within["warranty"].sum()), int((~within["warranty"]).sum())
        if re.search(r"\bchiem\b|\bti le\b|\bty le\b|%|\bphan tram\b", text) and paid:
            return "percent", round(warranty / paid * 100 + 1e-9, 2)
        if asks_count:
            return "number", warranty
        return None
    if asks_count and re.search(r"khach quen|(?:tu )?2 lan tro len|hai lan tro len|nhieu lan", text):
        period = _period(question, as_of, engine)
        paid = _within(tickets, period)
        counts = paid[~paid["warranty"]].groupby("plate").size()
        return "number", int((counts >= 2).sum())
    if asks_count and re.search(r"\b(?:luot|phieu|xe)\b", text):
        for asked, tokens in JOBS:
            if re.search(asked, text):
                period = _period(question, as_of, engine)
                paid = _within(tickets, period)
                paid = paid[~paid["warranty"]]
                return "number", int(paid["work"].map(lambda w: _has_job(w, tokens)).sum())
        if re.search(r"\bphieu\b|\bluot xe\b", text) and not re.search(r"\bnao\b|\bmo\b|\bgi\b|\bnhat\b", text):
            # every ticket of the period, warranty visits included: "kỳ này có mấy phiếu sửa"
            return "number", int(len(_within(tickets, _period(question, as_of, engine))))
    return None
