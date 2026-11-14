import re
import calendar
from datetime import datetime, date, timedelta
from typing import Optional, Dict, Any, Tuple
from dataclasses import dataclass
import pandas as pd
from datamate.engine_core.config import DATA_TRAIN_DIR

@dataclass
class TimeScope:
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    prev_start_date: Optional[str] = None
    prev_end_date: Optional[str] = None
    shift: Optional[str] = None
    start_hour: Optional[int] = None
    end_hour: Optional[int] = None
    is_cumulative: bool = False
    raw_expression: str = ""
    time_grain: str = "day"

# The question set's calendar.csv (§2). The pipeline sets it from its set folder (/data in the
# image), so a solver that builds TemporalEngine() without a path reads the same calendar; the
# train copy is only the fallback outside a pipeline.
_DEFAULT_CALENDAR: Optional[str] = None
_LOADED: Dict[str, Tuple[pd.DataFrame, Dict[str, Any]]] = {}


def set_default_calendar(calendar_path: str) -> None:
    global _DEFAULT_CALENDAR
    _DEFAULT_CALENDAR = str(calendar_path)


def _load_calendar(calendar_path: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """The calendar frame and date -> row, read once per file."""
    if calendar_path not in _LOADED:
        frame = pd.read_csv(calendar_path)
        frame["date"] = frame["date"].astype(str)
        _LOADED[calendar_path] = (frame, frame.set_index("date").to_dict(orient="index"))
    return _LOADED[calendar_path]


class TemporalEngine:
    def __init__(self, calendar_path: Optional[str] = None):
        if calendar_path is None:
            calendar_path = _DEFAULT_CALENDAR or str(DATA_TRAIN_DIR / "calendar.csv")
        frame, info = _load_calendar(str(calendar_path))
        self.cal_df = frame.copy()
        self.date_to_info = info

    def get_tet_range(self, year: int) -> Tuple[str, str]:
        start_row = self.cal_df[(self.cal_df["lunar_year"] == year - 1) & 
                                (self.cal_df["lunar_month"] == 12) & 
                                (self.cal_df["lunar_day"] == 23)]
        end_row = self.cal_df[(self.cal_df["lunar_year"] == year) & 
                              (self.cal_df["lunar_month"] == 1) & 
                              (self.cal_df["lunar_day"] == 10)]
        start_date = start_row["date"].values[0] if len(start_row) > 0 else f"{year}-01-20"
        end_date = end_row["date"].values[0] if len(end_row) > 0 else f"{year}-02-10"
        return str(start_date), str(end_date)

    def resolve(self, text: str, as_of_date_str: str) -> TimeScope:
        """The period a question names.

        A reading that found no period, or only a year, is read again from the question
        without marks ("thảng 7 năm 2025", "quỷ 1": a slip in a mark hides the keyword), and
        then with a slipped period phrase mended ("hom na" -> "hom nay", period_slips) or a
        slipped month word before a month and a year ("thán 7 năm 2026", month_slips). The
        narrower period wins: it is the one that read more of the question.
        """
        from datamate.question.normalizer import fold
        folded = fold(text)
        quarter = quarter_slips(folded)
        if quarter != folded:  # "quí 4/2025", "auý 3/2025": read as a month without the quarter word
            scope = self._read(quarter, as_of_date_str)
            if not _unread(scope):
                scope.raw_expression = text
                return scope
        scope = self._read(text, as_of_date_str)
        if not _coarse(scope):
            return scope
        tries = [folded] if folded != text.lower() else []
        if _unread(scope):
            mended = period_slips(folded)
            if mended != folded:
                tries.append(mended)
        for mend in (month_slips, month_words):
            month = mend(folded)
            if month != folded:
                tries.append(month)
        for other_text in tries:
            other = self._read(other_text, as_of_date_str)
            if not _unread(other) and _span(other) < _span(scope):
                other.raw_expression = text
                scope = other
        return scope

    def _read(self, text: str, as_of_date_str: str) -> TimeScope:
        as_of = datetime.strptime(as_of_date_str, "%Y-%m-%d").date()
        t = text.lower()
        # Telex typo normalization
        t = (
            t.replace("quys", "quy")
             .replace("thangs", "thang")
             .replace("ngayf", "ngay")
             .replace("hoom nay", "hom nay")
             .replace("hoom", "hom")
             .replace("mooix", "moi")
             .replace("quaan", "quan")
             .replace("ddown", "don")
             .replace("binhf", "binh")
        )
        scope = TimeScope(raw_expression=text, end_date=as_of_date_str)

        # 0. Rolling X days ("14 ngày gần nhất", "7 ngày qua", "trong 14 ngày")
        m_x_days = re.search(r'(\d+)\s*(?:ngày|ngay)\s*(?:gần nhất|gan nhat|qua|trước|truoc|vừa qua)', t)
        if m_x_days:
            n_days = int(m_x_days.group(1))
            start_d = as_of - timedelta(days=n_days - 1)
            scope.start_date = start_d.strftime("%Y-%m-%d")
            scope.end_date = as_of_date_str
            scope.time_grain = "day"
            return scope

        # Explicit ranges and ISO dates have priority over cumulative wording.
        m_range_short = re.search(r"(?:từ|tu)\s*(\d{1,2})[/.-](\d{1,2})\s*(?:đến|den|tới|toi|-)\s*(\d{1,2})[/.-](\d{1,2})[/.-](\d{2,4})", t)
        if m_range_short:
            d1, m1, d2, m2, y2 = map(int, m_range_short.groups())
            year = y2 + 2000 if y2 < 100 else y2
            scope.start_date = f"{year:04d}-{m1:02d}-{d1:02d}"
            scope.end_date = f"{year:04d}-{m2:02d}-{d2:02d}"
            scope.time_grain = "range"
            return scope

        m_iso = re.search(r"(?:ngày|ngay)?\s*(\d{4})[-/](\d{1,2})[-/](\d{1,2})", t)
        if m_iso:
            y, mth, d = map(int, m_iso.groups())
            value = f"{y:04d}-{mth:02d}-{d:02d}"
            scope.start_date = value
            scope.end_date = value
            scope.time_grain = "day"
            return scope

        # 1. Shifts (Ca sáng, Ca chiều)
        if any(w in t for w in ["ca sáng", "ca sang"]):
            scope.shift = "morning"
            scope.start_hour = 6
            scope.end_hour = 14
        elif any(w in t for w in ["ca chiều", "ca chieu"]):
            scope.shift = "afternoon"
            scope.start_hour = 14
            scope.end_hour = 22

        # 2. Year-to-date ("từ đầu năm", "từ 1/1", accented or not)
        if any(w in t for w in [
            "từ đầu năm", "tu dau nam", "đầu năm tới nay", "dau nam toi nay",
            "tu ngay 1/1", "từ ngày 1/1", "tu 1/1", "từ 1/1", "1/1 đến hết", "1/1 den het"
        ]):
            scope.start_date = f"{as_of.year:04d}-01-01"
            scope.end_date = as_of_date_str
            scope.time_grain = "year"
            return scope

        # 2.5 Cumulative ("tính đến hôm nay", "đến hết ngày", "còn nợ", "còn tồn") - NOT when starting from 1/1
        if any(w in t for w in ["tính đến", "tinh den", "đến hết ngày", "den het ngay", "đến ngày", "den ngay", "tới hết", "toi het", "đến hết hôm nay", "den het hom nay", "đến hết hnay", "den het hnay"]) and not any(w in t for w in ["tu ngay", "từ ngày", "tu 1/1", "từ 1/1", "1/1"]) and not (len(re.findall(r"\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}", t)) >= 2):
            scope.is_cumulative = True
            scope.time_grain = "cumulative"
            m = re.search(r'(?:đến hết ngày|den het ngay|đến ngày|den ngay|tính đến ngày|tinh den ngay)\s*(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})', t)
            if m:
                d, mth, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
                scope.end_date = f"{y:04d}-{mth:02d}-{d:02d}"
            else:
                scope.end_date = as_of_date_str
            scope.start_date = "1970-01-01"
            return scope

        # 3. "Hôm nay", "Bữa nay", "Hnay"
        if any(w in t for w in ["hôm nay", "hom nay", "bữa nay", "bua nay", "hnay"]):
            if not any(k in t for k in ["từ đầu", "tu dau", "tháng này", "thang nay", "tuần này", "tuan nay"]):
                scope.start_date = as_of_date_str
                scope.end_date = as_of_date_str
                scope.time_grain = "day"
                return scope

        # 4. "Hôm qua", "Bữa qua", "Bữa hôm qua", "Hqua"
        if any(w in t for w in ["hôm qua", "hom qua", "bữa qua", "bua qua", "hqua"]):
            yest = as_of - timedelta(days=1)
            yest_str = yest.strftime("%Y-%m-%d")
            scope.start_date = yest_str
            scope.end_date = yest_str
            scope.time_grain = "day"
            return scope

        # 5. "N ngày gần nhất"
        m_ndays = re.search(r'(\d+)\s*(?:ngày|ngay)\s*(?:gần nhất|gan nhat|gần đây|gan day|vừa qua|vua qua|trở lại đây|tro lai day)', t)
        if m_ndays:
            n = int(m_ndays.group(1))
            st = as_of - timedelta(days=n - 1)
            scope.start_date = st.strftime("%Y-%m-%d")
            scope.end_date = as_of_date_str
            scope.time_grain = "range"
            return scope

        # 5.5 Date Range: "từ d1/m1/y1 đến d2/m2/y2", "giai đoạn d1/m1/y1 - d2/m2/y2"
        m_dates = re.findall(r'(\d{1,2})[/.-](\d{1,2})[/.-](\d{2,4})', t)
        if len(m_dates) >= 2 and any(w in t for w in ["từ", "tu", "đến", "den", "tới", "toi", "giai đoạn", "giai doan", "khoảng", "khoang", "-", "heet", "het"]):
            d1, m1, y1 = int(m_dates[0][0]), int(m_dates[0][1]), int(m_dates[0][2])
            d2, m2, y2 = int(m_dates[-1][0]), int(m_dates[-1][1]), int(m_dates[-1][2])
            if y1 < 100: y1 += 2000
            if y2 < 100: y2 += 2000
            scope.start_date = f"{y1:04d}-{m1:02d}-{d1:02d}"
            scope.end_date = f"{y2:04d}-{m2:02d}-{d2:02d}"
            scope.time_grain = "range"
            return scope

        # 6. Specific date: dd/mm/yyyy or dd/mm/yy
        m_date = re.search(r'(?:ngày\s*|ngay\s*)?(\b\d{1,2})[/.-](\d{1,2})[/.-](\d{2,4})\b', t)
        if m_date:
            d, mth, y = int(m_date.group(1)), int(m_date.group(2)), int(m_date.group(3))
            if y < 100:
                y += 2000
            d_str = f"{y:04d}-{mth:02d}-{d:02d}"
            scope.start_date = d_str
            scope.end_date = d_str
            scope.time_grain = "day"
            return scope

        # 7. "Tuần này"
        if any(w in t for w in ["tuần này", "tuan nay", "tuần ni", "tuan ni"]):
            weekday = as_of.weekday()
            mon = as_of - timedelta(days=weekday)
            scope.start_date = mon.strftime("%Y-%m-%d")
            scope.end_date = as_of_date_str
            scope.time_grain = "week"
            return scope

        # 8. "Tuần trước", "Tuần rồi"
        if any(w in t for w in ["tuần trước", "tuan truoc", "tuần rồi", "tuan roi", "tuần vừa rồi", "tuan vua roi"]):
            weekday = as_of.weekday()
            mon_this_week = as_of - timedelta(days=weekday)
            mon_last_week = mon_this_week - timedelta(days=7)
            sun_last_week = mon_this_week - timedelta(days=1)
            scope.start_date = mon_last_week.strftime("%Y-%m-%d")
            scope.end_date = sun_last_week.strftime("%Y-%m-%d")
            scope.time_grain = "week"
            return scope

        # 9. "Từ đầu năm"
        if any(w in t for w in ["từ đầu năm", "tu dau nam", "đầu năm tới nay", "dau nam toi nay"]):
            scope.start_date = f"{as_of.year:04d}-01-01"
            scope.end_date = as_of_date_str
            scope.time_grain = "year"
            return scope

        # 10. "Tết", "Dịp Tết"
        m_tet = re.search(r'(?:tết|tet|dịp tết|dip tet|mùa tết|mua tet)(?:\s*(?:năm|nam))?\s*(\d{4})?', t)
        if m_tet and ("tết" in t or "tet" in t):
            y_str = m_tet.group(1)
            year = int(y_str) if y_str else as_of.year
            st_tet, en_tet = self.get_tet_range(year)
            scope.start_date = st_tet
            scope.end_date = en_tet
            scope.time_grain = "range"
            d_st = datetime.strptime(st_tet, "%Y-%m-%d").date()
            d_en = datetime.strptime(en_tet, "%Y-%m-%d").date()
            span_days = (d_en - d_st).days + 1
            prev_en = d_st - timedelta(days=1)
            prev_st = prev_en - timedelta(days=span_days - 1)
            scope.prev_start_date = prev_st.strftime("%Y-%m-%d")
            scope.prev_end_date = prev_en.strftime("%Y-%m-%d")
            return scope

        # 11. "Tháng này", "Tháng ni"
        if any(w in t for w in ["tháng này", "thang nay", "tháng ni", "thang ni", "tháng hiện tại", "thang hien tai", "thang nay", "th nay"]):
            scope.start_date = f"{as_of.year:04d}-{as_of.month:02d}-01"
            scope.end_date = as_of_date_str
            scope.time_grain = "month"
            prev_m = as_of.month - 1
            prev_y = as_of.year
            if prev_m == 0:
                prev_m = 12
                prev_y -= 1
            max_day_prev = calendar.monthrange(prev_y, prev_m)[1]
            end_day_prev = min(as_of.day, max_day_prev)
            if any(k in t for k in ["cùng kỳ", "cung ky", "năm ngoái", "nam ngoai", "năm trước", "nam truoc"]):
                prev_y = as_of.year - 1
                end_day_prev = min(as_of.day, calendar.monthrange(prev_y, as_of.month)[1])
                scope.prev_start_date = f"{prev_y:04d}-{as_of.month:02d}-01"
                scope.prev_end_date = f"{prev_y:04d}-{as_of.month:02d}-{end_day_prev:02d}"
            else:
                scope.prev_start_date = f"{prev_y:04d}-{prev_m:02d}-01"
                scope.prev_end_date = f"{prev_y:04d}-{prev_m:02d}-{end_day_prev:02d}"
            return scope

        # 12. Quý (Quarter) - MUST be parsed before month
        m_quarter = re.search(r'(?:quý|quy|q)\s*([1-4])(?:\s*[/.-]|\s*(?:năm|nam)\s*)?(\d{2,4})?', t)
        if m_quarter:
            q = int(m_quarter.group(1))
            y_str = m_quarter.group(2)
            if y_str:
                yr = int(y_str)
                if yr < 100:
                    yr += 2000
            else:
                cur_q = (as_of.month - 1) // 3 + 1
                yr = as_of.year if q <= cur_q else as_of.year - 1
            start_m = (q - 1) * 3 + 1
            end_m = q * 3
            end_d = calendar.monthrange(yr, end_m)[1]
            scope.start_date = f"{yr:04d}-{start_m:02d}-01"
            scope.end_date = f"{yr:04d}-{end_m:02d}-{end_d:02d}"
            scope.time_grain = "quarter"
            return scope

        # 13. Multi-month range: "Từ tháng M1/Y1 tới/đến tháng M2/Y2", "các tháng M1/Y1, M2/Y2 và M3/Y3"
        raw_multi = re.findall(r'(?:(?:tháng|thang|th|t)\s*|\b)(\d{1,2})[/.-](\d{2,4})\b', t)
        m_multi_mths = [(int(m), int(y)) for m, y in raw_multi if 1 <= int(m) <= 12]
        if len(m_multi_mths) >= 2 and any(w in t for w in ["từ", "tu", "đến", "den", "tới", "toi", "các tháng", "cac thang", "xét", "xet", "trong", "tháng nào", "thang nao", "lớn nhất", "lon nhat", "nhỏ nhất", "nho nhat", "nhiều nhất", "nhieu nhat"]):
            m1, y1 = m_multi_mths[0]
            m2, y2 = m_multi_mths[-1]
            if y1 < 100: y1 += 2000
            if y2 < 100: y2 += 2000
            if 1 <= m2 <= 12 and 2020 <= y2 <= 2030:
                max_d2 = calendar.monthrange(y2, m2)[1]
                scope.start_date = f"{y1:04d}-{m1:02d}-01"
                scope.end_date = f"{y2:04d}-{m2:02d}-{max_d2:02d}"
                scope.time_grain = "range"
                return scope

        # 14. Specific month: "Tháng M/Y", "Tháng M năm Y", "10/25", "2/26", "Th4/2026", "11-2025"
        m_month_year = re.search(r'(?:(?:tháng|thang|th|t)\s*|\b)(\d{1,2})[/.-](\d{2,4})\b', t)
        if m_month_year:
            mth = int(m_month_year.group(1))
            yr = int(m_month_year.group(2))
            if yr < 100:
                yr += 2000
            if 1 <= mth <= 12 and 2020 <= yr <= 2030:
                max_d = calendar.monthrange(yr, mth)[1]
                scope.start_date = f"{yr:04d}-{mth:02d}-01"
                scope.end_date = f"{yr:04d}-{mth:02d}-{max_d:02d}"
                scope.time_grain = "month"

                # Check if comparing to same month previous year ("cùng kỳ năm trước")
                if any(k in t for k in ['cùng kỳ', 'cung ky', 'cùng kỳ năm trước', 'cung ky nam truoc', 'năm ngoái', 'nam ngoai']) or 'năm 2025' in t and yr == 2026:
                    scope.prev_start_date = f"{yr - 1:04d}-{mth:02d}-01"
                    p_max = calendar.monthrange(yr - 1, mth)[1]
                    scope.prev_end_date = f"{yr - 1:04d}-{mth:02d}-{p_max:02d}"
                else:
                    pm = mth - 1
                    py = yr
                    if pm == 0:
                        pm = 12
                        py -= 1
                    p_max_d = calendar.monthrange(py, pm)[1]
                    scope.prev_start_date = f"{py:04d}-{pm:02d}-01"
                    scope.prev_end_date = f"{py:04d}-{pm:02d}-{p_max_d:02d}"
                return scope

        # 14.1 Month with text "năm": e.g. "tháng 11 năm 2025", or a four-digit year with no "năm" ("tháng 5 2025")
        m_my_text = re.search(r'(?:tháng|thang|th|t)\s*(\d{1,2})\s*(?:(?:năm|nam)\s*(\d{2,4})|,?\s+(\d{4}))\b', t)
        if m_my_text:
            mth = int(m_my_text.group(1))
            yr = int(m_my_text.group(2) or m_my_text.group(3))
            if yr < 100: yr += 2000
            if 1 <= mth <= 12 and 2020 <= yr <= 2030:
                max_d = calendar.monthrange(yr, mth)[1]
                scope.start_date = f"{yr:04d}-{mth:02d}-01"
                scope.end_date = f"{yr:04d}-{mth:02d}-{max_d:02d}"
                scope.time_grain = "month"
                if any(k in t for k in ["cùng kỳ", "cung ky", "năm ngoái", "nam ngoai", "năm trước", "nam truoc"]):
                    p_y = yr - 1
                    scope.prev_start_date = f"{p_y:04d}-{mth:02d}-01"
                    scope.prev_end_date = f"{p_y:04d}-{mth:02d}-{calendar.monthrange(p_y, mth)[1]:02d}"
                return scope

        # 15. "Tháng trước", "Tháng rồi" (Relative, only if no specific month was specified)
        if any(w in t for w in ["tháng trước", "thang truoc", "tháng rồi", "thang roi"]):
            prev_m = as_of.month - 1
            prev_y = as_of.year
            if prev_m == 0:
                prev_m = 12
                prev_y -= 1
            max_day_prev = calendar.monthrange(prev_y, prev_m)[1]
            scope.start_date = f"{prev_y:04d}-{prev_m:02d}-01"
            scope.end_date = f"{prev_y:04d}-{prev_m:02d}-{max_day_prev:02d}"
            scope.time_grain = "month"
            return scope

        # 16. Month only (without year): "tháng 4"
        m_month_only = re.search(r'(?:tháng|thang|th|t)\s*(\d{1,2})\b', t)
        if m_month_only:
            mth = int(m_month_only.group(1))
            if 1 <= mth <= 12:
                yr = as_of.year if mth <= as_of.month else as_of.year - 1
                max_d = calendar.monthrange(yr, mth)[1]
                scope.start_date = f"{yr:04d}-{mth:02d}-01"
                scope.end_date = f"{yr:04d}-{mth:02d}-{max_d:02d}"
                scope.time_grain = "month"
                return scope

        # 17. Entire Year
        m_year = re.search(r'(?:năm|nam)\s*(\d{4})', t)
        if m_year:
            yr = int(m_year.group(1))
            scope.start_date = f"{yr:04d}-01-01"
            scope.end_date = f"{yr:04d}-12-31"
            scope.time_grain = "year"
            return scope
            scope.start_date = f"{yr:04d}-01-01"
            scope.end_date = f"{yr:04d}-12-31"
            scope.time_grain = "year"
            return scope

        # Fallback to cumulative up to as_of
        scope.start_date = "1970-01-01"
        scope.end_date = as_of_date_str
        scope.is_cumulative = True
        return scope


FALLBACK_START = "1970-01-01"
# Period phrases the reader knows, written without marks, and the one-word shorthands.
PERIOD_PHRASES = (("hom", "nay"), ("hom", "qua"), ("bua", "nay"), ("bua", "qua"), ("tuan", "nay"),
                  ("tuan", "truoc"), ("tuan", "roi"), ("thang", "nay"), ("thang", "truoc"), ("thang", "roi"))
PERIOD_WORDS = ("hnay", "hqua")
SLIP_RARE = 30  # a word asked this often is a word of its own, not a slip ("nào", "tới", "nha")


def _unread(scope: TimeScope) -> bool:
    """The reader's last resort: no period found (a real "tính đến" is grain "cumulative")."""
    return scope.start_date == FALLBACK_START and scope.time_grain == "day"


def _coarse(scope: TimeScope) -> bool:
    return _unread(scope) or scope.time_grain == "year"


def _span(scope: TimeScope) -> int:
    try:
        return (date.fromisoformat(str(scope.end_date)) - date.fromisoformat(str(scope.start_date))).days
    except ValueError:
        return 1 << 30


YEAR = re.compile(r"(?:19|20)\d\d")


def month_slips(folded: str) -> str:
    """The month word one letter off, or glued to the word before it, right before a month
    and a year: "than 7 nam 2026", "trongghang 8 nam 2025", "thnag 7 2026". A month number
    and a year after it say the word was "tháng"; without them nothing is mended."""
    from datamate.question.context_speller import WORD, _distance
    tokens = WORD.findall(folded)
    out = list(tokens)
    changed = False
    for i in range(len(tokens) - 2):
        word, month, after = tokens[i], tokens[i + 1], tokens[i + 2:i + 4]
        if word == "thang" or not month.isdigit() or not 1 <= int(month) <= 12:
            continue
        if not (YEAR.fullmatch(after[0]) or (after[0] == "nam" and len(after) > 1 and YEAR.fullmatch(after[1]))):
            continue
        if len(word) >= 4 and _distance(word, "thang") <= 1:
            out[i], changed = "thang", True
            continue
        for cut in range(2, len(word) - 3):  # "trong" + "ghang"
            if _distance(word[cut:], "thang") <= 1:
                out[i], changed = f"{word[:cut]} thang", True
                break
    return " ".join(out) if changed else folded


# A month written as a word, without marks: "tháng bày" (a slip of "bảy") reads "thang bay".
# "sau" is not one ("tháng sau" is next month), nor "nam" ("tháng năm nay"); "từ" is no "tư"
# when a day or a start follows ("tháng từ ngày 5").
MONTH_WORDS = re.compile(r"\bthang (muoi mot|muoi hai|mot|gieng|hai|ba|tu|bon|bay|tam|chin|muoi|chap)\b"
                         r"(?! (?:ngay|dau|khi|luc|hom)\b)")
MONTH_NUMBERS = {"muoi mot": 11, "muoi hai": 12, "mot": 1, "gieng": 1, "hai": 2, "ba": 3, "tu": 4, "bon": 4,
                 "bay": 7, "tam": 8, "chin": 9, "muoi": 10, "chap": 12}


def month_words(folded: str) -> str:
    """A month written as a word whose marks slipped ("tháng bày"), as its number."""
    return MONTH_WORDS.sub(lambda m: f"thang {MONTH_NUMBERS[m.group(1)]}", folded)


def quarter_slips(folded: str) -> str:
    """The quarter word written "quí" (its other spelling) or one letter off ("auý"), right
    before a quarter number and a year: "qui 4/2025", "auy 3/2025". Without the word the
    number reads as a month. A word asked often ("qua") is a word of its own."""
    from datamate.question.context_speller import _distance, load_model
    model = load_model()

    def mend(found: re.Match) -> str:
        word = found.group(1)
        rare = model is None or model.unigrams.get(word, 0) < SLIP_RARE
        if word == "qui" or (len(word) == 3 and word != "quy" and rare and _distance(word, "quy") == 1):
            return "quy" + found.group(2)
        return found.group(0)

    return QUARTER_SLIP.sub(mend, folded)


QUARTER_SLIP = re.compile(r"\b([a-z]{3})(\s*[1-4]\s*(?:/\s*|\s+nam\s+|\s+)(?:19|20)\d\d)\b")


def period_slips(folded: str) -> str:
    """A period phrase with one word slipped, mended: "hom na", "hoay nay", "tuan troc", "hny".

    One word of the phrase is as written, the other within a typing slip of its word (one
    edit, two for a word of four letters or more), and nearer to it than to any other word
    that makes a phrase with the word as written: "thág này" is "tháng này", not "tuần này";
    "buon qua" is "bữa qua" ("tuần qua" is no phrase). The pair as written
    is never asked in the train questions, and the slipped word is rare there, so "hôm nào",
    "tháng tới", "tháng năm" stay as they are. A shorthand ("hnay") is mended only from a
    letter dropped, added or swapped ("hny", "qhua"), not changed: "hoạy chất" is no day.
    Used only when no period was read at all.
    """
    from datamate.question.context_speller import WORD, _distance, load_model
    model = load_model()
    if model is None:
        return folded
    tokens = WORD.findall(folded)
    rare = lambda w: model.unigrams.get(w, 0) < SLIP_RARE

    def slip(w: str, target: str) -> int:
        """Edits from target to w when w can be a slip of it, else 0."""
        if w == target:
            return 0
        d = _distance(w, target)
        return d if d <= (2 if len(w) >= 4 else 1) else 0

    def nearest(w: str, targets) -> Optional[str]:
        """The one target w is a slip of, nearest; none when two are as near."""
        scored = sorted((d, t) for t in set(targets) if (d := slip(w, t)))
        if not scored or (len(scored) > 1 and scored[0][0] == scored[1][0]):
            return None
        return scored[0][1]

    shorthand = lambda w, t: _distance(w, t) == 1 and (len(w) != len(t) or sorted(w) == sorted(t))
    out = list(tokens)
    for i, token in enumerate(tokens):
        if rare(token) and token not in PERIOD_WORDS:
            hits = [w for w in PERIOD_WORDS if shorthand(token, w)]
            if len(hits) == 1:
                out[i] = hits[0]
    for i in range(len(tokens) - 1):
        a, b = tokens[i], tokens[i + 1]
        if (a, b) in PERIOD_PHRASES or model.bigrams.get(f"{a} {b}", 0):
            continue
        y = nearest(b, [y for x, y in PERIOD_PHRASES if x == a]) if rare(b) else None
        if y:
            out[i + 1] = y
            continue
        x = nearest(a, [x for x, y in PERIOD_PHRASES if y == b]) if rare(a) else None
        if x:
            out[i] = x
    return " ".join(out)
