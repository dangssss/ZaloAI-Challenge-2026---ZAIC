"""The P0 planner with the lab's additions in front of it; engine_core/ code is used unchanged.

Answers that contradict the question are withheld (datamate/solvers/intent.py).

Order per question: optional question normalisation (datamate/question/normalizer.py),
then the view solvers (datamate/solvers/view_solvers.py), then engine_core.planner.SemanticPlanner.
View answers pass through the planner's own type and sanity guard.

The router trusts a P0 answer by the solver that gave it, read from the planner's reason.
Some planner branches give no reason; for those the reason becomes the branch's own
section comment ("# E0. Average Order Revenue ..."), found from the line that set the
answer (line numbers only; the planner's values are never touched). Each branch then earns its own trust instead of sharing one "no reason" entry.
"""

from __future__ import annotations

import inspect
import os
import re
import sys
from typing import Any, Optional

from datamate.engine_core.planner import SemanticPlanner, detect_expected_type
from datamate.engine_core.temporal import TemporalEngine
from datamate.engine.plan_context import UNRESOLVED_START, build_sales_context, product_key, resolve_period
from datamate.solvers.intent import EXPIRY_WORDS, TOTAL_REVENUE_REASON, contradiction
from datamate.question.normalizer import fold_tokens

# What a "which ..." question asks for, on folded words; first match wins.
# A bare "khách" is often the agent of a product question ("hàng nào được khách
# ưa chuộng nhất" asks which product), so the product pattern comes first — and
# "khách hàng nào" is excluded from it, because there the customer *is* the noun.
ASKED_KINDS = (("staff", re.compile(r"\bnhan vien\b|\bthu ngan\b")),
               ("supplier", re.compile(r"\bnha cung cap\b|\bncc\b")),
               ("product", re.compile(r"(?<!khach )\b(?:hang|mon|san pham|mat hang|thuoc|sp) nao\b"
                                      r"|\bban chay\b")),
               ("customer", re.compile(r"\bkhach\b")))


def _safe_expected_type(question: str) -> str:
    from datamate.question.normalizer import fold
    q_fold = fold(question)
    expected = detect_expected_type(question)
    if expected == "percent":
        if re.search(r"\b(?:bao nhieu|bn|bnhiu|may)\s+(?:chai|lon|kg|hop|vien|goi|cai|chiec|khach|don|ly|tuyp|mon|sp)\b", q_fold):
            return "number"
        if not any(k in q_fold for k in ["%", "phan tram", "ti le", "ty le", "tang", "giam", "bien dong"]):
            return "number"
    if expected == "list":
        if re.search(r"\b(?:con may|may cai|may chai|may hop|may vien|may don|may mon)\b", q_fold) and not re.search(r"\btop\b|\bcac\b|\bnhung\b|\blan luot\b|\bva\b", q_fold):
            return "number"
    return expected


def kind_names(ws: Any) -> dict[str, set[str]]:
    """The shop's staff, customer, product and supplier names, as keys."""
    context = build_sales_context(ws)
    lines, purchase = context.lines, context.views.views.get("purchase")
    names = {kind: set(lines[column].dropna().map(product_key))
             for kind, column in (("staff", "staff"), ("customer", "customer_name"), ("product", "product"))}
    supplier = next((c for c in ("supplier", "supplier_name") if purchase is not None and c in purchase), None)
    names["supplier"] = set(purchase[supplier].dropna().map(product_key)) if supplier else set()
    return {kind: {n for n in values if n} for kind, values in names.items()}

# Northern and southern words for one thing, folded: a question says "đậu phụ rán", the menu
# "đậu hũ chiên". Both sides map to one word before names are compared.
REGIONAL_WORDS = (("dau phu", "dau hu"), ("ran", "chien"), ("hoa qua", "trai cay"), ("gang tay", "bao tay"),
                  ("tat chan", "bao chan"), ("coc sac", "cu sac"), ("thit lon", "thit heo"), ("ngo", "bap"),
                  ("vung", "me"), ("lac", "dau phong"), ("mi chinh", "bot ngot"), ("xi dau", "nuoc tuong"))


def regional(words: str) -> str:
    """Space-padded folded words with each northern word put as its southern twin."""
    for north, south in REGIONAL_WORDS:
        words = words.replace(f" {north} ", f" {south} ")
    return words


PlannerResult = tuple[str, Any, float, Optional[str]]

# "# E3.95 Customer Group Revenue Share (%)" -> "E3.95 Customer Group Revenue Share"
SECTION = re.compile(r"^\s*#\s*([A-Z]\d+(?:\.\d+)?[a-z]?\.?\s+[^(\"\n]+)")
# `answer_type, raw_val, ... = "number", ...` sets an answer; `answer_type = "abstain"` clears it.
ASSIGNMENT = re.compile(r"^\s*answer_type\s*(?:,\s*\w+\s*)*=\s*\"(\w+)\"")
NOT_AN_ANSWER = (None, "abstain")


def planner_sections(function: Any = SemanticPlanner.plan_and_execute) -> list[tuple[int, str]]:
    """(first line, title) of every labelled section of a planner function, in file order."""
    lines, start = inspect.getsourcelines(function)
    return [(start + offset, re.sub(r"\s+", " ", match.group(1)).strip(" .-"))
            for offset, line in enumerate(lines) if (match := SECTION.match(line))]


def answer_lines(function: Any = SemanticPlanner.plan_and_execute) -> tuple[set[int], set[int]]:
    """Lines of a planner function that set `answer_type` to an answer, and lines that set it to abstain."""
    lines, start = inspect.getsourcelines(function)
    sets, clears = set(), set()
    for offset, line in enumerate(lines):
        if match := ASSIGNMENT.match(line):
            (clears if match.group(1) == "abstain" else sets).add(start + offset)
    return sets, clears


def section_at(sections: list[tuple[int, str]], line: Optional[int]) -> Optional[str]:
    """Title of the section a line belongs to: the nearest labelled section above it."""
    if line is None:
        return None
    titles = [title for first, title in sections if first <= line]
    return titles[-1] if titles else None


class AnsweringLine:
    """Traces one call of the planner: the line of the branch that set its answer.

    Every branch runs only while `answer_type` is still "abstain", so the first answer
    assignment since the last reset is the branch that answered. Only line numbers are
    read: touching frame locals from a trace function can change them on Python 3.12.
    """

    def __init__(self, code: Any, sets: set[int], clears: set[int]):
        self.code, self.sets, self.clears = code, sets, clears
        self.line: Optional[int] = None

    def __call__(self, frame: Any, event: str, arg: Any) -> Any:
        return self._local if frame.f_code is self.code else None

    def _local(self, frame: Any, event: str, arg: Any) -> Any:
        number = frame.f_lineno
        if event == "line":
            if number in self.clears:
                self.line = None
            elif number in self.sets and self.line is None:
                self.line = number
        elif event == "exception" and number == self.line:
            self.line = None  # the assignment failed inside a try; the answer was not set there
        return self._local


class LabPlanner:
    """Drop-in replacement for SemanticPlanner.plan_and_execute in lab runs."""

    def __init__(self, temporal_engine: Optional[TemporalEngine] = None,
                 use_view_solvers: bool = True, normalize_questions: bool = False,
                 use_micro_canonicalizer: bool = False, use_template_router: bool = True):
        self.planner = SemanticPlanner(temporal_engine)
        self.temporal_engine = self.planner.temporal_engine
        self.use_view_solvers = use_view_solvers
        self.normalize_questions = normalize_questions
        self.use_micro_canonicalizer = use_micro_canonicalizer
        self.use_template_router = use_template_router
        self.sections = planner_sections()
        self.sets, self.clears = answer_lines()

    def plan_and_execute(self, question: str, as_of_date: str, ws: Any) -> PlannerResult:
        asked, read = question, None
        if self.normalize_questions:
            from datamate.question.normalizer import normalize_question, shop_vocabulary
            read = normalize_question(question, protected=shop_vocabulary(ws))
            question = read.text
        answer_type, value, confidence, reason = self._answer(question, as_of_date, ws)
        if answer_type in (None, "abstain") and getattr(self, "use_template_router", True):
            try:
                from datamate.router.template_router import get_template_router
                router = get_template_router()
                matched_q = router.canonicalize(question, min_score=0.45)

                if matched_q and matched_q.lower().strip() != question.lower().strip():
                    a2, v2, c2, r2 = self._answer(matched_q, as_of_date, ws)
                    if a2 not in (None, "abstain"):
                        answer_type, value, confidence, reason = a2, v2, c2, f"{r2} [template_routed]"
            except Exception:
                pass
        if getattr(self, "use_micro_canonicalizer", False):
            question, (answer_type, value, confidence, reason) = self._mended(
                asked, read, question, (answer_type, value, confidence, reason), as_of_date, ws)
        why = contradiction(question, answer_type, reason)
        if not why and answer_type == "string" and self._wrong_kind(question, value, ws):
            why = "wrong_kind"
        if not why and answer_type in ("number", "percent") and TOTAL_REVENUE_REASON.search(reason or "") \
                and self._names_one(question, ws):
            why = "named_vs_total_revenue"
        if not why and answer_type == "date" and self._date_outside(question, as_of_date, value):
            why = "date_outside_period"
        if not why and answer_type not in (None, "abstain", "unanswerable") and self._read_another_month(question, as_of_date, reason):
            why = "month_outside_period"
        if why:  # the branch answered another question than the one asked (p0/intent.py)
            return "abstain", None, 0.0, f"intent {why}: {reason}"
        return answer_type, value, confidence, reason

    def _mended(self, asked: str, read: Any, question: str, result: PlannerResult,
                as_of_date: str, ws: Any) -> tuple[str, PlannerResult]:
        """Read the question again as the micro-LLM rewrites it, when it is worth a rewrite.

        Asked when P0 abstained or the question is doubtful (a slip, an unread word, marks lost:
        "Thang bay co may dh huy" holds a month the word rules read only marked). The rewrite
        counts only when faithful: the same letters once marks are folded away. Then
        - P0 abstained: the rewrite's answer stands;
        - both read the same answer: it stands;
        - they differ: the plain reading missed what the mended one read ("prefer", the
          default), or neither is trusted and P0 abstains ("defer", DATAMATE_CANON_MODE).
        """
        answer_type = result[0]
        try:
            from datamate.llm.canonicalizer import doubtful, faithful, get_canonicalizer
            from datamate.question.normalizer import normalize_question, shop_vocabulary
            protected = shop_vocabulary(ws)
            unread = answer_type in (None, "abstain")
            if not unread and (read is None or not doubtful(asked, read, protected)):
                return question, result

            # Extract shop entity names to mask before canonicalizing
            names = getattr(ws, "_kind_names", None)
            if names is None:
                try:
                    names = kind_names(ws)
                    ws._kind_names = names
                except Exception:
                    names = {}
            shop_entities = set().union(*names.values()) if names else set()

            rewritten = get_canonicalizer().canonicalize(asked, entities=shop_entities)
            if not rewritten or rewritten.strip() == asked.strip() or not faithful(asked, rewritten, protected):
                return question, result
            mended = normalize_question(rewritten, protected=protected).text if self.normalize_questions else rewritten
            if mended == question:
                return question, result
            again = self._answer(mended, as_of_date, ws)
            if again[0] in (None, "abstain"):
                return question, result
            if unread or (again[0], again[1]) == (result[0], result[1]):
                return mended, (*again[:3], f"{again[3]} [canonicalized]")
            if os.environ.get("DATAMATE_CANON_MODE", "prefer") == "defer":
                return question, ("abstain", None, 0.0, f"canonicalized reading differs: {again[3]}")
            return mended, (*again[:3], f"{again[3]} [canonicalized over {result[3]}]")
        except Exception:
            return question, result

    def _names_one(self, question: str, ws: Any) -> bool:
        """The question names one product, customer, staff member or supplier of the shop, word for word.

        The whole-shop revenue answers "Tháng 5 Tai nghe bluetooth X1 bán được mấy tiền"
        or "Lương Chí Đức tháng 4 bán bao nhiêu tiền" with every item and every seller.
        A name of two words or more, all of them in a row, is a name and not a common word.
        """
        names = getattr(ws, "_kind_names", None)
        if names is None:
            try:
                names = kind_names(ws)
            except Exception:
                return False
            ws._kind_names = names
        words = regional(" " + " ".join(fold_tokens(question)) + " ")
        for known in names.values():
            for name in known:
                tokens = regional(" " + " ".join(fold_tokens(name)) + " ").split()
                if len(tokens) >= 2 and any(len(t) > 2 for t in tokens) and f" {' '.join(tokens)} " in words:
                    return True
                # the head word said another way ("cốc sạc nhanh 25W Samsung"): the rest of a long name in a row
                if len(tokens) >= 4 and f" {' '.join(tokens[1:])} " in words:
                    return True
        return False

    def _wrong_kind(self, question: str, value: Any, ws: Any) -> bool:
        """The answer names another kind of thing than the question asks (a product for a staff question).

        Reworded train questions showed it ("nhân viên bán tốt nhất" answered with a product);
        on the train questions themselves it withholds nothing.
        """
        words = " ".join(fold_tokens(question))
        asked = next((kind for kind, pattern in ASKED_KINDS if pattern.search(words)), None)
        if asked is None:
            return False
        names = getattr(ws, "_kind_names", None)
        if names is None:
            try:
                names = kind_names(ws)
            except Exception:
                return False
            ws._kind_names = names
        answer = product_key(value)
        if not names.get(asked) or answer in names[asked]:
            return False
        return any(answer in known for kind, known in names.items() if kind != asked)

    def _date_outside(self, question: str, as_of_date: str, value: Any) -> bool:
        """A day or month answer outside the window the question names ("ngày nào cao nhất tháng 6 2025" -> 2026-06-07).

        Expiry questions are left alone: a lot's expiry date lies after the window by nature.
        On train no date answer falls outside its window.
        """
        if EXPIRY_WORDS.search(" ".join(fold_tokens(question))):
            return False
        try:
            period = resolve_period(self.temporal_engine, question, as_of_date)
        except Exception:
            return False
        answer = str(value)
        if len(answer) == 7:
            from datamate.solvers.sequence_solvers import asked_months
            if answer in {month for month, _, _ in asked_months(question, as_of_date)}:
                return False  # "tháng 2, tháng 3, tháng 4/2026 tháng nào ...": one of the months listed
        start, end = (period.start[:7], period.end[:7]) if len(answer) == 7 else (period.start, period.end)
        return not start <= answer <= end

    def _read_another_month(self, question: str, as_of_date: str, reason: Any) -> bool:
        """The branch names the month it read ("Mặt hàng lãi gộp cao nhất 2026-08") and the
        question names a window outside it ("T9/2025 món mô lời nhứt")."""
        months = re.findall(r"(?<![\d-])(\d{4}-\d{2})(?![\d-])", str(reason or ""))
        if not months:
            return False
        try:
            period = resolve_period(self.temporal_engine, question, as_of_date)
        except Exception:
            return False
        return not any(period.start[:7] <= month <= period.end[:7] for month in months)

    def _open_period(self, question: str, as_of_date: str) -> bool:
        """engine_core.planner read everything up to the as-of date where the question names a window.

        Only engine_core.planner's answers are checked: the lab solvers read the period with
        resolve_period themselves. engine_core.temporal matches whole keywords, so a half-repaired phrase ("tuan trước" from
        "tuan trc") leaves its start unresolved and the planner sums all the data: 2.7 billion
        for a week's 34 million on train. plan_context.resolve_period reads both spellings;
        when it finds a bounded window the planner did not, the answer is withheld. A question
        that asks up to a day ("đến hết ngày 15/04") is open in both and keeps its answer.
        """
        if str(self.temporal_engine.resolve(question, as_of_date).start_date or "") > UNRESOLVED_START:
            return False
        try:
            resolve_period(self.temporal_engine, question, as_of_date)
        except Exception:
            return False
        return True

    def _answer(self, question: str, as_of_date: str, ws: Any) -> PlannerResult:
        if self.use_view_solvers:
            from datamate.solvers.percent_solvers import solve as solve_percents
            from datamate.solvers.ranking_solvers import solve as solve_rankings
            from datamate.solvers.share_solvers import solve as solve_shares
            from datamate.solvers.sequence_solvers import solve_sequence, solve_dual
            from datamate.solvers.prescription_solvers import solve_prescription
            from datamate.solvers.stock_value_solver import solve_stock_value
            from datamate.solvers.unit_solvers import solve_unit_quantity, solve_product_quantity
            from datamate.solvers.category_revenue_solver import solve_category_revenue
            from datamate.solvers.product_solvers import solve_specific_product
            from datamate.solvers.customer_solvers import (
                solve_customer_threshold, solve_product_threshold,
                solve_customer_group_revenue, solve_customer_debt_changes,
            )
            from datamate.solvers.debt_solver import solve_debt
            from datamate.solvers.expiry_solver import solve_nearest_expiry_lot
            from datamate.solvers.delivery_solver import solve_delivery_count
            from datamate.solvers.order_solvers import solve_order_count
            from datamate.solvers.payment_solver import solve_payment_revenue
            from datamate.solvers.table_solver import solve_table
            from datamate.solvers.unanswerable_solver import solve_unanswerable
            from datamate.solvers.stock_change_solver import solve_stock_change
            from datamate.solvers.view_solvers import solve

            from datamate.solvers.shift_solvers import solve_shift
            from datamate.solvers.order_solvers import solve_order_threshold, solve_day_count, solve_aov
            from datamate.solvers.category_revenue_solver import solve_category_revenue
            from datamate.solvers.product_solvers import solve_specific_product

            unans = solve_unanswerable(question, as_of_date, ws, self.temporal_engine)
            if unans:
                return unans

            exp = solve_nearest_expiry_lot(question, as_of_date, ws, self.temporal_engine)
            if exp:
                return self.planner._enforce_type_guard(*exp, "date", ws, question)

            cdc = solve_customer_debt_changes(question, as_of_date, ws, self.temporal_engine)
            if cdc:
                return self.planner._enforce_type_guard(*cdc, "list", ws, question)

            debt_res = solve_debt(question, as_of_date, ws, self.temporal_engine)
            if debt_res:
                return self.planner._enforce_type_guard(*debt_res, debt_res[0], ws, question)

            from datamate.solvers.profit_solver import solve_gross_profit
            profit_res = solve_gross_profit(question, as_of_date, ws, self.temporal_engine)
            if profit_res:
                return self.planner._enforce_type_guard(*profit_res, profit_res[0], ws, question)

            cgr = solve_customer_group_revenue(question, as_of_date, ws, self.temporal_engine)
            if cgr:
                return self.planner._enforce_type_guard(*cgr, "number", ws, question)

            shift = solve_shift(question, as_of_date, ws, self.temporal_engine)
            if shift:
                return self.planner._enforce_type_guard(*shift, shift[0], ws, question)

            day_cnt = solve_day_count(question, as_of_date, ws, self.temporal_engine)
            if day_cnt:
                return self.planner._enforce_type_guard(*day_cnt, "number", ws, question)

            # §1/§3/§6 shares (category, active ingredient, prescription, channel,
            # payment, customer group, loyalty) are one measure over another; the
            # denominator is always the whole shop's revenue in the same period.
            # Runs before every money solver: "nhóm X đóng góp bao nhiêu % doanh thu"
            # is a ratio, and solve_category_revenue would answer it with the
            # numerator alone (13 wrong percent answers on train, 0 losses when moved).
            shared = solve_shares(question, as_of_date, ws, self.temporal_engine)
            if shared:
                return self.planner._enforce_type_guard(*shared, "percent", ws, question)

            # "nhóm X, mặt hàng nào doanh thu cao nhất" names an item; the group's total
            # below would answer it with a number
            from datamate.solvers.ranking_solvers import solve_group_top_revenue
            group_top = solve_group_top_revenue(question, as_of_date, ws, self.temporal_engine)
            if group_top:
                return self.planner._enforce_type_guard(*group_top, group_top[0], ws, question)

            cat_rev = solve_category_revenue(question, as_of_date, ws, self.temporal_engine)
            if cat_rev:
                return self.planner._enforce_type_guard(*cat_rev, "number", ws, question)

            prod_sol = solve_specific_product(question, as_of_date, ws, self.temporal_engine)
            if prod_sol:
                return self.planner._enforce_type_guard(*prod_sol, "number", ws, question)

            ot = solve_order_threshold(question, as_of_date, ws, self.temporal_engine)
            if ot:
                return self.planner._enforce_type_guard(*ot, "number", ws, question)

            aov = solve_aov(question, as_of_date, ws, self.temporal_engine)
            if aov:
                return self.planner._enforce_type_guard(*aov, "number", ws, question)

            sc = solve_stock_change(question, as_of_date, ws, self.temporal_engine)
            if sc:
                return self.planner._enforce_type_guard(*sc, sc[0], ws, question)

            deliv = solve_delivery_count(question, as_of_date, ws, self.temporal_engine)
            if deliv:
                return self.planner._enforce_type_guard(*deliv, "number", ws, question)

            pay = solve_payment_revenue(question, as_of_date, ws, self.temporal_engine)
            if pay:
                return self.planner._enforce_type_guard(*pay, pay[0], ws, question)

            pt = solve_product_threshold(question, as_of_date, ws, self.temporal_engine)
            if pt:
                return self.planner._enforce_type_guard(*pt, "number", ws, question)

            oc = solve_order_count(question, as_of_date, ws, self.temporal_engine)
            if oc:
                return self.planner._enforce_type_guard(*oc, "number", ws, question)

            sv = solve_stock_value(question, as_of_date, ws, self.temporal_engine)
            if sv:
                return self.planner._enforce_type_guard(*sv, "number", ws, question)

            # §1/§2/§5 percentage families (price windows, shift gaps, period changes)
            # are ratios of two defined measures; checked first to avoid scalar unit interception.
            percent = solve_percents(question, as_of_date, ws, self.temporal_engine)
            if percent:
                return self.planner._enforce_type_guard(*percent, "percent", ws, question)

            seq = solve_sequence(question, as_of_date, ws, self.temporal_engine)
            if seq:
                return self.planner._enforce_type_guard(*seq, seq[0], ws, question)

            dual = solve_dual(question, as_of_date, ws, self.temporal_engine)
            if dual:
                return self.planner._enforce_type_guard(*dual, "list", ws, question)

            rx = solve_prescription(question, as_of_date, ws, self.temporal_engine)
            if rx:
                return self.planner._enforce_type_guard(*rx, "number", ws, question)

            cr = solve_category_revenue(question, as_of_date, ws, self.temporal_engine)
            if cr:
                return self.planner._enforce_type_guard(*cr, "number", ws, question)

            ct = solve_customer_threshold(question, as_of_date, ws, self.temporal_engine)
            if ct:
                return self.planner._enforce_type_guard(*ct, "number", ws, question)

            uq = solve_unit_quantity(question, as_of_date, ws, self.temporal_engine)
            if uq:
                return self.planner._enforce_type_guard(*uq, "number", ws, question)

            pq = solve_product_quantity(question, as_of_date, ws, self.temporal_engine)
            if pq:
                return self.planner._enforce_type_guard(*pq, "number", ws, question)

            tbl = solve_table(question, as_of_date, ws, self.temporal_engine)
            if tbl:
                return self.planner._enforce_type_guard(*tbl, "table", ws, question)

            # §3 rankings and §2/§3 clock questions have exact rulebook definitions:
            # a deterministic answer beats a model guess whenever both are possible.
            ranked = solve_rankings(question, as_of_date, ws, self.temporal_engine)
            if ranked:
                return self.planner._enforce_type_guard(*ranked, _safe_expected_type(question), ws, question)
            # §1/§3/§6 shares (category, active ingredient, prescription, channel,
            # payment, customer group, loyalty) are one measure over another; the
            # denominator is always the whole shop's revenue in the same period.
            shared = solve_shares(question, as_of_date, ws, self.temporal_engine)
            if shared:
                return self.planner._enforce_type_guard(*shared, "percent", ws, question)
            result = solve(question, as_of_date, ws, self.temporal_engine)
            if result:
                # Same type/sanity guard the planner applies to its own solvers.
                return self.planner._enforce_type_guard(*result, _safe_expected_type(question), ws, question)
        answer_type, value, confidence, reason = self._planner_answer(question, as_of_date, ws)
        if answer_type not in (None, "abstain", "unanswerable") and self._open_period(question, as_of_date):
            return "abstain", None, 0.0, f"intent open_period: {reason}"
        return answer_type, value, confidence, reason

    def _planner_answer(self, question: str, as_of_date: str, ws: Any) -> PlannerResult:
        """The planner's answer; a branch that gives no reason is named by its section."""
        tracer = AnsweringLine(SemanticPlanner.plan_and_execute.__code__, self.sets, self.clears)
        previous = sys.gettrace()
        sys.settrace(tracer)
        try:
            answer_type, value, confidence, reason = self.planner.plan_and_execute(question, as_of_date, ws)
        finally:
            sys.settrace(previous)
        if answer_type not in NOT_AN_ANSWER and not reason:
            title = section_at(self.sections, tracer.line)
            reason = f"planner {title}" if title else "planner unlabelled branch"
        return answer_type, value, confidence, reason
