"""The DataMate pipeline, stage by stage as in the architecture diagram (see README.md).

    question -> 1 normalise -> 2 temporal -> 3 router & schema guard
             -> 4a P0 solvers | 4b LLM QuerySpec -> 5 DuckDB / rulebook engine
             -> 6 verifier -> 7 governor -> submission row

Every submitted answer, P0 or LLM, passes the verifier (answer_guard.check);
sales answers of the LLM branch are also recomputed on DuckDB (DPC check).

Policies (to compare on held-out data):
    router     P0 answers only when its solver is trusted (train-learned table), else LLM, P0 as fallback;
               where both answer and differ, the arbiter (train-learned) may keep P0's answer
    tiered     hieple241's flow: P0 answers alone only when its solver is >= 98% right on
               train, else the LLM; an LLM answer is withheld when answers with its engine
               status were right <= 50% on train (guard/llm_trust.py); a withheld or empty LLM
               answer falls back to P0's when P0's solver is right > 50% (algorithm 18)
    p0_first   P0 answers whenever it can, LLM only where P0 abstains
    llm_first  LLM answers whenever it can, P0 as fallback
    p0_only    no LLM

Under every policy the schema guard answers `unanswerable` first (§7: the shop does not
record what is asked, or the period is outside its data), and every answer, P0 or LLM,
passes the verifier.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from datamate.engine_core.decision import DecisionController
from datamate.engine_core.output import OutputFormatter
from datamate.engine_core.temporal import TemporalEngine, set_default_calendar
from datamate.guard.answer_guard import check
from datamate.guard.criterion import unmeasured
from datamate.guard.criterion_judge import recorded
from datamate.guard.intent_view import get_intent_view

# Branches where P0's answer stands alone; the intent view may withhold it (Pipeline._intent).
INTENT_GATED = frozenset({"p0", "p0_defined_term", "p0_reads_more", "p0_fallback"})
INTENT_LOCK = threading.Lock()  # one encoder, used by the pipeline's worker threads in turn
from datamate.engine_core.planner import detect_expected_type
from datamate.guard.arbiter import Arbiter, disagree
from datamate.solvers.intent import ASKS_AMOUNT, ASKS_ENTITY, QUALIFIERS, named_item, unread
from datamate.solvers.planner import LabPlanner
from datamate.ingest.workspace import get_lab_workspace, load_lab_workspace
from datamate.engine.plan_context import PlanError, build_sales_context, resolve_period
from datamate.engine.plan_executor import word_rule_answer
from datamate.evaluation.question_log import executed, record as log_record, recording
from datamate.evaluation.run_monitor import timed
from datamate.runlog import current
from datamate.engine.query_engine import execute_hybrid_duckdb, execute_spec
from datamate.question.normalizer import fold_tokens, normalize_question, shop_vocabulary
from datamate.guard.llm_trust import LLMTrust
from datamate.guard.p0_confidence import Confidence, features as confidence_features, question_vocab, signature_words
from datamate.guard.router import TIERED_TRUST_MIN, TRUST_MIN, TRUST_PATH, Route, TrustTable, route, signature
from datamate.guard.schema_guard import missing_information
from datamate.guard.spec_check import hint as spec_hint, misread
from datamate.ingest.semantic_layer import get_layer
from datamate.ingest.shop_profile import get_profile
from datamate.llm.local_model import DEFAULT_BACKEND, DEFAULT_MODEL, MODELS, LocalModel
from datamate.llm.examples import ExampleStore
from datamate.llm.query_parser import REPAIR_TRIES, QueryParser
from datamate.llm.rulebook import load_rules
from datamate.paths import CHECKPOINTS, TRAIN_DIR

POLICIES = ("router", "tiered", "p0_first", "llm_first", "p0_only")
# A trusted P0 answer whose solver left a qualifier of the question unread is checked against
# the LLM's. Trusting P0 alone on its train record (relearned after hieple241's solvers) lost
# internal_test 0.9221 -> 0.9076: solvers written from train questions match a keyword and
# drop the rest of a new shop's question. Checking every trusted answer doubled the LLM calls.
CROSS_CHECK = True
# A P0 answer the intent view doubts is asked of the parser before it is withheld: the same
# value from the parser's own reading of the question keeps it. DATAMATE_INTENT_LLM=0: withheld.
INTENT_LLM = os.environ.get("DATAMATE_INTENT_LLM", "1") != "0"
# The parser's own answer replaces a P0 answer the intent view doubts when its engine status
# was right this often on the train shops (resources/llm_trust.json).
INTENT_LLM_PRECISION = 0.8
# Also checked: a trusted P0 answer to a question with a word nothing could read, and one that
# canon's rewrite gave in place of P0's own answer. When the parser reads such a question it
# agreed with P0's right answers ~99 % of the time on the wild sets. DATAMATE_READ_CHECK=0: off.
READ_CHECK = os.environ.get("DATAMATE_READ_CHECK", "1") != "0"
# Also checked: a trusted P0 answer the per-question confidence (guard/p0_confidence.py) puts
# below its threshold. It is computed from the trace, no LLM call. DATAMATE_P0_CONFIDENCE=0: off.
CONFIDENCE = Confidence.load() if os.environ.get("DATAMATE_P0_CONFIDENCE", "1") != "0" else None
# Below this confidence a P0 answer the LLM could not confirm is withheld: out of shop on the
# train sets, P0 answers under 0.5 were right 6 times of 47 (0.5-0.6: 16 of 27).
P0_ALONE_FLOOR = 0.5
# What a shop sold or how many orders it had: a flow over a period. The rulebook has no
# default period, and no train question asks one without a period; P0 answering it over
# all the data read the question's period nowhere ("30 ngày gần đê", "số đơn hoom ngày nay").
FLOW_REASON = re.compile(r"total revenue|planner e[45]\.|order / bill count|planner e0\.1c|"
                         r"^§1/§2 (?:số lượng đơn hàng|doanh thu)$", re.IGNORECASE)


@dataclass
class TimeScope:
    start: Optional[str]
    end: Optional[str]
    outside_data: bool


@dataclass
class Trace:
    normalized: str = ""
    time: Optional[TimeScope] = None
    route: Optional[Route] = None
    p0: Optional[dict[str, Any]] = None
    p0_reason: Optional[str] = None
    llm: Optional[dict[str, Any]] = None
    llm_status: Optional[str] = None
    guard: Optional[str] = None
    final_branch: str = ""
    seconds: float = 0.0
    steps: dict[str, float] = field(default_factory=dict)  # seconds per step (evaluation/run_monitor.py)
    extra: dict[str, Any] = field(default_factory=dict)


def schema_guard(question: str, time: TimeScope, ws: Any) -> Optional[str]:
    """Why the shop data cannot answer the question (§7), or None."""
    if time.outside_data:
        return "Kỳ hỏi nằm ngoài khoảng ngày có dữ liệu của shop"
    missing = missing_information(question, get_profile(ws))
    return f"Shop không ghi {missing}" if missing else None


def resolve_time(question: str, as_of_date: str, engine: TemporalEngine, ws: Any) -> TimeScope:
    """Period the question names, and whether it lies wholly outside the shop data (§7)."""
    try:
        period = resolve_period(engine, question, as_of_date)
    except PlanError:
        return TimeScope(None, None, False)
    context = build_sales_context(ws)
    outside = bool(context.data_start and context.data_end
                   and (period.end < context.data_start or period.start > context.data_end))
    return TimeScope(period.start, period.end, outside)


def _run_spec(question: dict[str, Any], spec: Any, ws: Any, engine: Any) -> tuple[dict[str, Any], str]:
    """execute_spec, logged with its arguments for the question's record (question_log.py)."""
    prediction, status = execute_spec(question, spec, ws, engine)
    from dataclasses import asdict, is_dataclass
    executed("src/datamate/engine/plan_executor.py::execute_spec",
             {"spec": asdict(spec) if is_dataclass(spec) else spec, "business_id": question.get("business_id"),
              "as_of_date": question.get("as_of_date")},
             prediction, status=status)
    return prediction, status


class Pipeline:
    def __init__(self, calendar_path: str, trust: TrustTable, parser: Any = None, policy: str = "router",
                 is_test: bool = False, data_dir: Optional[Path] = None, arbiter: Optional[Arbiter] = None,
                 llm_trust: Optional[LLMTrust] = None, use_micro_canonicalizer: bool = False):
        if policy not in POLICIES:
            raise ValueError(f"policy must be one of {POLICIES}")
        self.engine = TemporalEngine(calendar_path)
        set_default_calendar(calendar_path)  # solvers that build their own engine read this set's calendar
        self.p0 = LabPlanner(self.engine, use_view_solvers=True, normalize_questions=True,
                             use_micro_canonicalizer=use_micro_canonicalizer)
        self.decision = DecisionController()
        self.trust, self.parser, self.policy = trust, parser, policy
        self.arbiter = arbiter or Arbiter({})
        self.llm_trust = llm_trust or LLMTrust({})
        self.is_test, self.data_dir = is_test, data_dir
        # question text -> wall-clock start of the batch that rewrote it ahead (answer_all)
        self.batch_started: dict[str, float] = {}

    def _p0(self, question: dict[str, Any], ws: Any) -> tuple[dict[str, Any], Optional[str]]:
        try:
            answer_type, value, confidence, reason = self.p0.plan_and_execute(question["question"], question["as_of_date"], ws)
            executed("src/datamate/solvers/planner.py::LabPlanner.plan_and_execute",
                     {"question": question["question"], "as_of_date": question["as_of_date"],
                      "business_id": question.get("business_id")},
                     {"type": answer_type, "answer": value}, rule=reason)
        except Exception as error:  # a P0 crash is an abstain, never a stop
            return OutputFormatter.format(question["id"], "abstain", None), f"P0 error {type(error).__name__}"
        prediction = self.decision.decide(question["id"], answer_type, value, confidence, reason)
        # The verifier sees every branch: a P0 answer that fails it is a P0 abstain, so the LLM gets the question.
        prediction, verdict = check(prediction, question["question"], ws)
        return prediction, reason if verdict == "ok" else f"{reason} [withheld: {verdict}]"

    def _rule(self, question: dict[str, Any], ws: Any) -> Optional[tuple[dict[str, Any], str]]:
        try:
            ruled = word_rule_answer(question, ws, self.engine)
        except Exception:  # noqa: BLE001  a rule bug leaves the question to P0 and the LLM
            return None
        if ruled is not None:
            executed("src/datamate/engine/plan_executor.py::word_rule_answer",
                     {"question": question["question"], "as_of_date": question["as_of_date"],
                      "business_id": question.get("business_id")}, ruled[0], rule=ruled[1])
        return ruled

    def _llm(self, question: dict[str, Any], normalized: str, ws: Any, trace: Trace) -> dict[str, Any]:
        try:
            layer = get_layer(ws)
            # llm_parse includes the wait for the server and, with several workers, for the
            # shared lock taken back after it (answer_all)
            with timed(trace, "llm_parse"):
                parsed = self.parser.parse(layer, normalized, question["as_of_date"])
            trace.llm = llm_record(parsed)
            trace.extra["spec"] = parsed.get("spec")
            with timed(trace, "execute"):
                prediction, status = _run_spec(question, parsed["spec"], ws, self.engine)
            for _ in range(REPAIR_TRIES):  # the engine could not run the spec: show the model why, run its rewrite
                with timed(trace, "llm_parse"):
                    revised = self.parser.revise(layer, parsed, status) if prediction.get("type") == "abstain" else None
                if revised is None:
                    break
                parsed = revised
                trace.llm = llm_record(parsed)
                trace.extra["spec"] = parsed.get("spec")
                with timed(trace, "execute"):
                    prediction, status = _run_spec(question, parsed["spec"], ws, self.engine)
            prediction, status = self._misread(question, normalized, layer, parsed, prediction, status, ws, trace)
        except Exception as error:  # a parser or engine bug is an abstain, counted in the trace, never a stop
            prediction, status = OutputFormatter.format(question["id"], "abstain", None), f"llm_error:{type(error).__name__}"
        trace.llm_status = status
        if prediction.get("type") == "unanswerable" and status == "unanswerable_spec" \
                and (trace.p0 or {}).get("type") not in (None, "abstain", "unanswerable"):
            # Only withhold when P0 had an actual positive answer (e.g. number/string), indicating dispute.
            prediction, status = OutputFormatter.format(question["id"], "abstain", None), "unanswerable_unconfirmed"
            trace.llm_status = status
        with timed(trace, "guard"):
            prediction, trace.guard = check(prediction, question["question"], ws)
        trace.extra["llm_prediction"] = prediction
        return prediction

    def _misread(self, question: dict[str, Any], normalized: str, layer: Any, parsed: dict[str, Any],
                 prediction: dict[str, Any], status: str, ws: Any, trace: Trace) -> tuple[dict[str, Any], str]:
        """A spec that ran but contradicts the question's words (guard/spec_check.py): one rewrite, else abstain.

        The LLM gate judges by engine status, which a spec answering another question shares
        with right ones ("nhóm X bán mấy ly" answered with the revenue).
        """
        if prediction.get("type") in ("abstain", "unanswerable") or status.startswith("rule:"):
            return prediction, status
        found = misread(normalized, parsed.get("raw"))
        if found is None:
            return prediction, status
        trace.extra["misread"] = list(found)
        with timed(trace, "llm_parse"):
            revised = self.parser.rewrite(layer, parsed, spec_hint(found), found[0])
        if revised is not None and misread(normalized, revised.get("raw")) is None:
            trace.llm = llm_record(revised)
            with timed(trace, "execute"):
                return _run_spec(question, revised["spec"], ws, self.engine)
        if found[0] == "value_not_asked" and isinstance(parsed.get("spec"), dict):
            bad_val = fold(found[1]).strip()
            spec = parsed["spec"]
            new_filters = [f for f in spec.get("filters", []) if fold(str(f.get("value", ""))).strip() != bad_val]
            new_part_filters = [f for f in spec.get("part_filters", []) if fold(str(f.get("value", ""))).strip() != bad_val]
            pruned_spec = {**spec, "filters": new_filters, "part_filters": new_part_filters}
            with timed(trace, "execute"):
                pruned_pred, pruned_status = _run_spec(question, pruned_spec, ws, self.engine)
            if pruned_pred.get("type") not in (None, "abstain"):
                return pruned_pred, f"pruned:{found[1]}"
        return OutputFormatter.format(question["id"], "abstain", None), f"misread:{found[0]}"

    def _fallback_ok(self, p0: dict[str, Any], reason: Optional[str], expected_type: Optional[str] = None, question_text: str = "") -> bool:
        if p0.get("type") in (None, "abstain"):
            return False
        if expected_type and not is_type_compatible(p0.get("type"), expected_type, question_text):
            return False
        precision = self.trust.precision(signature(reason, p0.get("type")))
        # Safe fallback: do not fall back to low-confidence P0 (avoid negative penalty)
        threshold = 0.85
        return (precision if precision is not None else self.trust.prior) >= threshold

    def answer(self, question: dict[str, Any]) -> tuple[dict[str, Any], Trace]:
        started = self.batch_started.get(question.get("question"), time.time())
        with recording() as calls:
            final, trace = self._answer(question)
        trace.extra["calls"] = calls
        trace.extra["elapsed_ms"] = int((time.time() - started) * 1000)
        waited = getattr(_QUEUE, "waited", None)
        if waited is not None:  # in line behind the other workers (answer_all)
            trace.steps["wait"], _QUEUE.waited = round(waited, 4), None
        run = current()
        if run is not None:  # every caller (submit, evaluation, ask) logs the same way
            run.question(trace_row(question, final, trace))
        return final, trace

    def _answer(self, question: dict[str, Any]) -> tuple[dict[str, Any], Trace]:
        started = time.perf_counter()
        trace = Trace()
        with timed(trace, "workspace"):  # the first question of a shop loads it; later ones find it cached
            ws = (load_lab_workspace(question["business_id"], self.data_dir) if self.data_dir
                  else get_lab_workspace(question["business_id"], is_test=self.is_test))
        with timed(trace, "normalize"):
            read = normalize_question(question["question"], protected=shop_vocabulary(ws))
            trace.normalized = read.text
            trace.extra["unread_words"] = list(read.unknown)
            trace.extra["read_changes"] = [rule for _, _, rule in read.changes]
        with timed(trace, "period"):
            trace.time = resolve_time(trace.normalized, question["as_of_date"], self.engine, ws)
        with timed(trace, "rule"):
            ruled = self._rule(question, ws)
        if ruled is not None:
            # An industry's own records (instalments, repair tickets, trade-ins, brand / size, fee
            # lines), read from the question's words: what P0 and the parser have no field for.
            (final, trace.p0_reason), trace.final_branch = ruled, "rule"
            trace.seconds = round(time.perf_counter() - started, 3)
            return final, trace
        with timed(trace, "p0"):
            p0, trace.p0_reason = self._p0(question, ws)
        trace.p0 = p0
        llm_available = self.parser is not None and self.policy != "p0_only"
        trust_min = TIERED_TRUST_MIN if self.policy == "tiered" else TRUST_MIN
        with timed(trace, "route"):
            trace.route = route(p0, trace.p0_reason, self.trust, schema_guard(trace.normalized, trace.time, ws),
                                llm_available, trust_min)
        if trace.route.branch == "unsupported":
            final, trace.final_branch = OutputFormatter.format(question["id"], "unanswerable", None, trace.route.reason), "guard"
        elif self.policy in ("router", "tiered") and p0.get("type") not in (None, "abstain") \
                and defined_term(trace.normalized, trace.p0_reason) \
                and not [w for w in unread(trace.normalized, trace.p0_reason) if not ASKED_WHO.search(w)]:
            # "khách sộp nhất", "mặt hàng ưa chuộng nhất": P0 answered by the rulebook's definition of
            # the very word asked, which no spec of the parser can say.
            final, trace.final_branch = p0, "p0_defined_term"
        elif not llm_available or (self.policy == "p0_first" and p0.get("type") != "abstain"):
            final, trace.final_branch = p0, "p0"
        elif self.policy in ("router", "tiered") and trace.route.branch == "p0":
            final, trace.final_branch = self._trusted_p0(question, p0, ws, trace)
        else:
            final, trace.final_branch = self._dual_consensus_judge(question, p0, self._llm(question, trace.normalized, ws, trace), ws, trace)
        if trace.final_branch != "guard":
            final = self._criterion(question, final, trace, ws)
        final = self._intent(question, final, trace, ws)
        final = one_name(trace.normalized, final, trace)
        trace.seconds = round(time.perf_counter() - started, 3)
        return final, trace

    def _intent(self, question: dict[str, Any], final: dict[str, Any], trace: Trace, ws: Any = None) -> dict[str, Any]:
        """P0 alone answered: the intent view (guard/intent_view.py) reads the question again.

        A noise-invariant encoder finds the nearest train questions; when the kind of answer P0
        gave is the kind of none of them (and they agree among themselves), P0 answered another
        question than the one asked, and the answer is withheld. A sales total or order count
        over no period (unbounded_flow) is doubted the same way. Answers the parser agreed with
        already have a second voice and are left alone.

        The neighbours can pull a question toward a frequent kind near it ("số lượng đơn hàng"
        toward "... ca chiều"): before withholding, the parser reads the question itself
        (INTENT_LLM). Its value equal to P0's keeps P0's answer; anything else withholds. A
        parser already asked for this question (trace.llm) is not asked again."""
        if trace.final_branch not in INTENT_GATED or final.get("type") in (None, "abstain", "unanswerable"):
            return final
        why = unbounded_flow(trace)
        view = None if why else get_intent_view()
        if view is not None:
            with INTENT_LOCK:
                why = view.disagrees(question["question"], trace.p0_reason or "", question.get("business_id"))
        if not why:
            return final
        trace.extra["intent_view"] = why
        if INTENT_LLM and ws is not None and trace.llm is None and self.parser is not None \
                and self.policy in ("router", "tiered"):
            llm = self._llm(question, trace.normalized, ws, trace)
            trace.extra["intent_llm"] = llm
            if llm.get("type") not in (None, "abstain") and not disagree(final, llm):
                trace.final_branch = "intent_llm_agreed"
                return final
            # The view doubts P0 and the parser read another value: the parser's answer stands
            # when its engine status was right often on train (7 of 8 such answers on the train
            # sets, where P0 was wrong every time).
            precision = self.llm_trust.precision(trace.llm_status)
            if llm.get("type") not in (None, "abstain", "unanswerable") and precision is not None \
                    and precision >= INTENT_LLM_PRECISION:
                trace.final_branch = "intent_llm_over_p0"
                return llm
        trace.final_branch = "intent_view"
        return OutputFormatter.format(question["id"], "abstain", None, why)

    def _criterion(self, question: dict[str, Any], final: dict[str, Any], trace: Trace, ws: Any = None) -> dict[str, Any]:
        """A ranking by a criterion nothing measures (guard/criterion.py) gets no value.

        Whatever measure P0 or the parser ranked by, it is not the one asked. Alone the check
        withholds the answer; with a second voice the answer is unanswerable (§7): P0 or the
        parser saying the data cannot answer, or the base model finding no column of the shop
        that records the criterion (guard/criterion_judge.py). A judge saying the shop does
        record it, or no judge, leaves the answer withheld.
        """
        trait = unmeasured(trace.normalized)
        if trait is None or final.get("type") == "unanswerable":
            return final
        trace.extra["criterion"] = trait
        said = ((trace.p0 or {}).get("type") == "unanswerable"
                or ((trace.llm or {}).get("raw") or {}).get("answer_type") == "unanswerable")
        if said:
            trace.final_branch = "criterion_unanswerable"
            return OutputFormatter.format(question["id"], "unanswerable", None, f"§7 tiêu chí không đo được: {trait}")
        judged = recorded(question["question"], ws) if ws is not None else None
        trace.extra["criterion_judge"] = judged
        if judged is False:
            trace.final_branch = "criterion_judged"
            return OutputFormatter.format(question["id"], "unanswerable", None, f"§7 dữ liệu không ghi tiêu chí: {trait}")
        if final.get("type") != "abstain":
            trace.final_branch = "criterion_withheld"
            return OutputFormatter.format(question["id"], "abstain", None)
        return final

    def _trusted_p0(self, question: dict[str, Any], p0: dict[str, Any], ws: Any, trace: Trace) -> tuple[dict[str, Any], str]:
        """A trusted P0 answer, checked against the LLM's when its solver left part of the question unread.

        The question's qualifiers that P0's reason does not name (intent.unread) are the
        sign; without one P0 answers alone. The LLM agreeing or having no answer keeps P0.
        """
        missed = unread(trace.normalized, trace.p0_reason) if CROSS_CHECK else []
        item = named_item(trace.normalized, trace.p0_reason, ws) if CROSS_CHECK else None
        if item:
            missed = [*missed, f"item {item}"]
        if CROSS_CHECK and READ_CHECK:
            # A word nothing could read may be the qualifier P0 skipped ("tôngf kho", "thu yồi");
            # a P0 answer to canon's rewrite that replaced P0's own answer rests on the rewrite alone.
            missed += [f"word {w}" for w in trace.extra.get("unread_words", [])]
            if "canonicalized over" in str(trace.p0_reason or ""):
                missed.append("rewrite over P0")
        sure = None
        if CROSS_CHECK and CONFIDENCE is not None:
            sure = CONFIDENCE.probability(self._confidence_signs(question, p0, trace))
            trace.extra["p0_confidence"] = round(sure, 4)
            if sure < CONFIDENCE.threshold:
                missed.append(f"confidence {sure:.2f}")
        if not missed:
            return p0, "p0"
        trace.extra["unread"] = missed
        llm = self._llm(question, trace.normalized, ws, trace)
        # P0 found the shop's data for the question; the parser calling it unanswerable has
        # missed it as surely as one with no answer (never right on the wild or canon sets).
        if llm.get("type") in ("abstain", "unanswerable"):
            if item:  # the whole shop's value for a question about one item is no answer to it
                return OutputFormatter.format(question["id"], "abstain", None), "p0_item_unread"
            if sure is not None and sure < P0_ALONE_FLOOR:  # no second voice for a likely wrong answer
                return OutputFormatter.format(question["id"], "abstain", None), "p0_doubted"
            return p0, "p0"
        if not disagree(p0, llm):
            return p0, "p0_agreed"
        return self._settle(question, p0, llm, trace, ws)

    def _confidence_signs(self, question: dict[str, Any], p0: dict[str, Any], trace: Trace) -> dict[str, float]:
        key = signature(trace.p0_reason, p0.get("type"))
        known = self.trust.table.get(key)
        met = signature_words().get(key, set())
        return confidence_features(question.get("question", ""), trace.normalized, trace.extra.get("read_changes", []),
                                   trace.extra.get("unread_words", []), trace.p0_reason, p0.get("type"),
                                   trace.route.p0_precision if trace.route else None, known.answered if known else 0,
                                   bool(trace.time and trace.time.start), question_vocab(), met.__contains__)

    def _settle(self, question: dict[str, Any], p0: dict[str, Any], llm: dict[str, Any], trace: Trace, ws: Any = None) -> tuple[dict[str, Any], str]:
        """P0 and the LLM disagree on a question P0's solver read only in part: evidence decides, else abstain."""
        q_text = trace.normalized or question.get("question", "")
        expected = detect_expected_type(q_text)
        kinds = (is_type_compatible(p0.get("type"), expected, q_text), is_type_compatible(llm.get("type"), expected, q_text))
        if kinds == (True, False):
            return p0, "p0_by_type"
        if kinds == (False, True) or reads_more(trace.llm):
            final, branch = self._dual_consensus_judge(question, p0, llm, ws, trace)
            return final, "llm_over_p0" if branch in ("llm", "llm_preferred", "hybrid_llm_consensus") else branch
        return OutputFormatter.format(question["id"], "abstain", None), "disputed"

    def _dual_consensus_judge(self, question: dict[str, Any], p0: dict[str, Any], llm: dict[str, Any], ws: Any, trace: Trace) -> tuple[dict[str, Any], str]:
        """5-Layer Dual-Track Consensus & Cross-Checking Engine.

        Tầng 1: Value Agreement (Đồng thuận giá trị lập tức)
        Tầng 2: Semantic-Guided Hybrid Execution (Dùng LLM soi đường, DuckDB làm toán)
        Tầng 3: Discrepancy Breakdown (Mổ xẻ nguyên nhân bất đồng trên 4 trục)
        Tầng 4: Consensus Rule (Luật Đa Số 2/3)
        Tầng 5: Zero-Error Shield (Chốt chặn bảo toàn điểm tối thượng)
        """
        q_text = trace.normalized or question.get("question", "")
        expected = detect_expected_type(q_text)
        if asks_a_name(q_text):
            expected = "string"
        p0_type = p0.get("type")
        llm_type = llm.get("type")

        # Early guards from Dang: name asked vs amount, p0 reads more, p0 fits shape
        if llm_type in ("number", "percent") and asks_a_name(q_text):
            llm = OutputFormatter.format(question["id"], "abstain", None)
            llm_type = "abstain"
        elif llm_type not in ("abstain", "unanswerable") and p0_reads_more(trace, p0):
            return p0, "p0_reads_more"
        elif p0_fits_the_shape(trace, p0, llm):
            return p0, "p0_shape"

        # Tầng 1: Value Agreement (Đồng thuận giá trị giữa P0 và LLM)
        if p0_type not in (None, "abstain") and llm_type not in (None, "abstain"):
            if not disagree(p0, llm):
                # When both engines agree on the exact value, empirical precision is near 100%.
                if not (asks_a_name(q_text) and p0_type in ("number", "percent")):
                    return p0, "p0_agreed"
            if p0_type == "unanswerable" and llm_type == "unanswerable":
                return p0, "consensus_unanswerable"

        # Unanswerable Handling: LLM or P0 recognizes out-of-scope/unanswerable question
        if llm_type == "unanswerable" and p0_type == "unanswerable":
            return llm, "consensus_unanswerable"
        if p0_type == "unanswerable":
            # P0 says the shop does not record it; an LLM value computed from the shop's
            # columns shows it does
            if llm_type not in (None, "abstain") and self.llm_trust.passes(trace.llm_status):
                return llm, "llm_over_p0_unanswerable"
            return p0, "p0_unanswerable"
        if llm_type == "unanswerable":
            if self.policy not in ("router", "tiered") or self.llm_trust.passes(trace.llm_status):
                return llm, "llm_unanswerable"
            return OutputFormatter.format(question["id"], "abstain", None), "llm_gated"

        # Tầng 2: Semantic-Guided Hybrid Execution (DuckDB deterministic calculation)
        engine = getattr(self, "engine", None) or TemporalEngine()
        spec = trace.extra.get("spec") if hasattr(trace, "extra") else None
        if spec is None and isinstance(getattr(trace, "llm", None), dict):
            spec = trace.llm.get("raw")
        hybrid_pred = None
        hybrid_status = "no_workspace"
        if ws is not None and spec is not None:
            hybrid_pred, hybrid_status = execute_hybrid_duckdb(question, spec, ws, engine)
            if hybrid_pred is not None:
                hybrid_pred, hybrid_verdict = check(hybrid_pred, question.get("question", ""), ws)
                if hybrid_verdict != "ok":
                    hybrid_pred = None
        if hasattr(trace, "extra"):
            trace.extra["hybrid_prediction"] = hybrid_pred
            trace.extra["hybrid_status"] = hybrid_status

        # Tầng 3: Discrepancy Breakdown on 4 Axes with Semantic Type Compatibility
        unmatched = unmatched_name(trace)

        # Axis 1: Type Guard (Rulebook §9). The expected type is a keyword guess: it only
        # breaks a tie between two kinds of answer, never vetoes a lone answer or a kind both
        # sides gave.
        two_kinds = p0_type not in (None, "abstain") and llm_type not in (None, "abstain") and p0_type != llm_type
        guess = expected if two_kinds else None
        p0_valid = p0_type not in (None, "abstain") and is_type_compatible(p0_type, guess, q_text) and not unmatched
        llm_valid = llm_type not in (None, "abstain") and is_type_compatible(llm_type, guess, q_text)
        if llm_type in ("number", "percent") and asks_a_name(q_text):
            llm_valid = False
        hybrid_valid = (hybrid_pred is not None and 
                        hybrid_pred.get("type") not in (None, "abstain") and 
                        is_type_compatible(hybrid_pred.get("type"), expected, q_text))

        # LLM trust gate
        if self.policy in ("router", "tiered") and llm_valid and not self.llm_trust.passes(trace.llm_status):
            llm_valid = False
            if hasattr(trace, "extra"):
                trace.extra["llm_gated"] = True

        # Tầng 4: Consensus Rule (Luật Đa Số 2/3)
        # Case A: V_Hybrid == V_LLM
        if hybrid_valid and llm_valid and not disagree(hybrid_pred, llm):
            return llm, "hybrid_llm_consensus"

        # Case B: V_Hybrid == V_P0
        if hybrid_valid and p0_valid and not disagree(hybrid_pred, p0):
            return p0, "hybrid_p0_consensus"

        def _check_fallback(cand, r, exp):
            try:
                return self._fallback_ok(cand, r, exp, q_text)
            except TypeError:
                return self._fallback_ok(cand, r)

        # Solo valid candidate
        if llm_valid and not p0_valid:
            if llm_type == "unanswerable":
                return llm, "llm_unanswerable"
            if self.policy not in ("router", "tiered") or self.llm_trust.passes(trace.llm_status):
                return llm, "llm_by_type" if llm_type == expected else "llm"
            return OutputFormatter.format(question["id"], "abstain", None), "llm_gated"

        if p0_valid and not llm_valid:
            if not unmatched and _check_fallback(p0, trace.p0_reason, expected):
                return p0, "p0_fallback"
            return OutputFormatter.format(question["id"], "abstain", None), "p0_low_confidence_blocked"

        # Both valid but disagree, hybrid inconclusive or unavailable
        if p0_valid and llm_valid:
            arbiter_prefers = False
            if self.policy in ("router", "tiered"):
                try:
                    arbiter_prefers = self.arbiter.prefers_p0(p0, llm, trace.p0_reason, expected, hybrid_pred)
                except TypeError:
                    arbiter_prefers = self.arbiter.prefers_p0(p0, llm, trace.p0_reason)
            if arbiter_prefers:
                if not unmatched and _check_fallback(p0, trace.p0_reason, expected):
                    return p0, "p0_arbiter"
            if self.policy not in ("router", "tiered") or self.llm_trust.passes(trace.llm_status):
                return llm, "llm"

        # Tầng 5: Zero-Error Shield
        return OutputFormatter.format(question["id"], "abstain", None), "zero_error_shield"

    def _judge(self, question: dict[str, Any], p0: dict[str, Any], llm: dict[str, Any], trace: Trace, ws: Any = None) -> tuple[dict[str, Any], str]:
        if ws is None and question.get("business_id"):
            ws = (load_lab_workspace(question["business_id"], getattr(self, "data_dir", None)) if getattr(self, "data_dir", None)
                  else get_lab_workspace(question["business_id"], is_test=getattr(self, "is_test", False)))
        return self._dual_consensus_judge(question, p0, llm, ws, trace)


# "khách nào mua nhiều nhất", "ai bán giỏi nhất": one name asked. "top 3", "5 món", "liệt kê",
# "những", "các" ask a list, which §9 writes as a list even with one element.
ONE_NAME = re.compile(r"\bnao\b.*\bnhat\b|\bnhat\b.*\bnao\b|\bai\b")
MANY_NAMES = re.compile(r"\btop\b|(?<!\d )\b\d{1,2} (?:mat hang|mon|san pham|sp|khach|nguoi|nhan vien|ma)\b|"
                        r"\bliet ke\b|\bnhung\b|\bcac\b|\bdanh sach\b")


def one_name(question: str, final: dict[str, Any], trace: Trace) -> dict[str, Any]:
    """A list of one name for a question that asks one name is that name (§9 string)."""
    answer = final.get("answer")
    if final.get("type") != "list" or not isinstance(answer, list) or len(answer) != 1 or not isinstance(answer[0], str):
        return final
    words = " ".join(fold_tokens(question))
    if not ONE_NAME.search(words) or MANY_NAMES.search(words):
        return final
    trace.extra["one_name"] = True
    return {**final, "type": "string", "answer": answer[0]}


def unbounded_flow(trace: Trace) -> Optional[str]:
    """P0 summed the shop's sales or counted its orders over all its data: the question's period went unread."""
    head = str(trace.p0_reason or "").split(" [")[0]  # "[canonicalized over …]" names the branch it replaced
    if trace.time is None or trace.time.start is not None or not FLOW_REASON.search(head):
        return None
    return f"no period read for {trace.p0_reason}"


def p0_reads_more(trace: Trace, p0: dict[str, Any]) -> bool:
    """P0's reason names a qualifier of the question ("nhóm gia vị") and the LLM's spec filters nothing.

    The LLM then answered the wider question: the shop's best item for "nhóm chăm sóc
    cá nhân, mặt hàng nào thu nhiều tiền nhất".
    """
    if p0.get("type") in (None, "abstain", "unanswerable"):
        return False
    spec = (trace.llm or {}).get("raw") or {}
    if spec.get("filters") or spec.get("part_filters"):
        return False
    words = " ".join(fold_tokens(trace.normalized))
    if whole_shop_unit(words) and "theo don vi" in " ".join(fold_tokens(str(trace.p0_reason or ""))):
        return True  # §3 "bán được bao nhiêu lon": only items counted in lon; an unfiltered spec sums every unit
    asked = {found.group(0) for found in QUALIFIERS.finditer(words)}
    return bool(asked - set(unread(trace.normalized, trace.p0_reason)))


def p0_fits_the_shape(trace: Trace, p0: dict[str, Any], final: dict[str, Any]) -> bool:
    """The LLM's answer has the wrong shape for the question and P0's has the right one:
    a list for "khách nào mua nhiều đơn nhất" (one name), a day for "tháng nào cao nhất" (§9: YYYY-MM)."""
    words = " ".join(fold_tokens(trace.normalized))
    if final.get("type") == "list" and p0.get("type") == "string" and re.search(r"\bnao\b.*\bnhat\b|\bnhat\b.*\bnao\b", words) \
            and not re.search(r"\btop\b|(?<!\d )\b\d{1,2} (?:mat hang|mon|san pham|sp|khach|nguoi)\b|liet ke|nhung (?:mon|mat hang|khach)", words):
        return True
    if final.get("type") == "date" and p0.get("type") == "date" and re.search(r"\bthang nao\b", words) \
            and len(str(final.get("answer"))) == 10 and len(str(p0.get("answer"))) == 7:
        return True
    return False


def whole_shop_unit(words: str) -> bool:
    from datamate.solvers.unit_solvers import AGGREGATE_UNIT_PATTERN, _whole_shop_unit
    return bool(AGGREGATE_UNIT_PATTERN.search(words)) or _whole_shop_unit(words)


DEFINED_TERM = re.compile(r"^§\d+ (.+?):")
TERM_FILLER = {"mat", "hang", "khach", "nhat", "tho", "ngay", "mon", "so"}
ASKED_WHO = re.compile(r"\bnao\b|^ai$")  # "khách nào", "ai": the question's form, not a filter


def defined_term(question: str, reason: Optional[str]) -> bool:
    """P0's reason gives a rulebook term and its definition ("§3 khách sộp nhất: ...") and the question uses that term."""
    found = DEFINED_TERM.match(reason or "")
    if not found:
        return False
    words = [w for w in fold_tokens(found.group(1)) if w not in TERM_FILLER]
    asked = set(fold_tokens(question))
    return bool(words) and all(w in asked for w in words)


def asks_a_name(question: str) -> bool:
    """The question asks which item, customer, supplier ... and no amount (p0/intent.py)."""
    words = " ".join(fold_tokens(question))
    return bool(ASKS_ENTITY.search(words)) and not ASKS_AMOUNT.search(words)

# Words that ask for several numbers at once. A bare "và" / "với" / comma does not:
# "doanh thu tháng 9 so với tháng 8" is one number.
MULTI_TARGET = re.compile(
    r"\b(?:moi ben|tung ben|moi loai|tung loai|moi thang|cac thang|lan luot|tuoi no|nhom tuoi|"
    r"chan va le|hop chan|cai le|tai quay|dien thoai|online|truc tiep|nhap|xuat)\b")


def is_type_compatible(cand_type: Optional[str], expected_type: Optional[str], question_text: str = "") -> bool:
    """Check if a candidate's answer type is semantically compatible with the question.

    Prevents false rejections from keyword heuristic mismatches while strictly
    enforcing Rulebook §9 (e.g. no numbers for names, no names for money).
    """
    if cand_type in (None, "abstain"):
        return False
    if cand_type == "unanswerable":
        return True
    if expected_type is None:
        return True
    if cand_type == expected_type:
        return True

    # Rulebook §9: Never allow number/percent when asking for a person or entity name
    if asks_a_name(question_text) and cand_type in ("number", "percent"):
        return False

    # whole words only: as substrings "va" is in "vay", "no" in "nong"
    q_clean = " ".join(fold_tokens(question_text))

    # Dual or multi-target questions: question asks for multiple numbers/quantities
    if cand_type == "list":
        if expected_type in ("number", "percent", "date", "string"):
            if MULTI_TARGET.search(q_clean):
                return True
            if len(re.findall(r"\b(?:bao nhieu|bn|bnhiu|may|mays)\b", q_clean)) >= 2:
                return True
            if re.search(r"\btop\b|\b\d+\s+(?:mat hang|mon|khach|sp|loai)\b", q_clean):
                return True

    # Table rankings vs list/string
    if cand_type == "table":
        if expected_type in ("list", "string") or re.search(r"\b(?:top|no|bang)\b", q_clean):
            return True

    # String vs list (e.g. top 1 vs singular name)
    if cand_type in ("string", "list") and expected_type in ("string", "list"):
        return True

    # Percent vs Number tolerance
    if cand_type in ("number", "percent") and expected_type in ("number", "percent"):
        return True

    return False


NARROWING_OPERATIONS = ("argmax", "argmin", "top_k", "list_values", "list_items", "table", "share")


def unmatched_name(trace: Trace) -> bool:
    """The question names an item, customer, staff ... the parser found nowhere in the data,
    and P0's reason does not name it either: P0 answered without it (a whole-shop total for
    "Xiaomi Redmi Note 14 bán được mấy chiếc"), so its answer is not a fallback."""
    if "_unresolved" not in str(trace.llm_status or ""):
        return False
    field = str(trace.llm_status).split(":")[-1].replace("_unresolved", "")
    spec = (trace.llm or {}).get("raw") or {}
    values = [f.get("value") for key in ("filters", "part_filters") for f in (spec.get(key) or [])
              if isinstance(f, dict) and f.get("column") in (field, f"{field}_name", "customer_key" if field == "customer" else field)]
    if not values:  # nothing named failed ("period_unresolved"): no sign P0 skipped a name
        return False
    reason = fold_tokens(str(trace.p0_reason or ""))
    joined = " ".join(reason)
    return not any(v is not None and (" ".join(fold_tokens(str(v))) in joined or names_in(fold_tokens(str(v)), reason))
                   for v in values)


def names_in(name: list[str], words: list[str]) -> bool:
    """The name's words appear together in `words`, one of its words may be off by a letter.

    The parser's "căm sóc cá nhân" is P0's "chăm sóc cá nhân"; a word with digits must be
    the same ("note 14" is not "note 15").
    """
    if not name:
        return False
    for start in range(len(words) - len(name) + 1):
        off = [(a, b) for a, b in zip(name, words[start:start + len(name)]) if a != b]
        if not off:
            return True
        if len(off) == 1 and one_letter_apart(*off[0]):
            return True
    return False


def one_letter_apart(a: str, b: str) -> bool:
    """One letter added, dropped or changed, in words of three letters or more without digits."""
    if min(len(a), len(b)) < 3 or any(c.isdigit() for c in a + b) or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    short, long = sorted((a, b), key=len)
    return any(long[:i] + long[i + 1:] == short for i in range(len(long)))


def reads_more(llm: Optional[dict[str, Any]]) -> bool:
    """The LLM's spec narrows or reshapes the question: filters, grouping, several measures, a ranking."""
    spec = (llm or {}).get("raw") or {}
    return bool(spec.get("filters") or spec.get("part_filters") or spec.get("group_by") or spec.get("compare")
                or len(spec.get("measures") or []) > 1 or spec.get("operation") in NARROWING_OPERATIONS)


def llm_record(parsed: dict[str, Any]) -> dict[str, Any]:
    """The part of a parse kept in the trace (the prompt itself is left out)."""
    return {k: parsed.get(k) for k in ("raw", "errors", "repairs", "retried", "revised", "latency_seconds",
                                       "input_tokens", "output_tokens")}


def trace_row(question: dict[str, Any], final: dict[str, Any], trace: Trace) -> dict[str, Any]:
    """One JSON-able line of the run log."""
    return {"id": question["id"], "business_id": question["business_id"], "question": question["question"],
            "normalized": trace.normalized, "time": trace.time.__dict__ if trace.time else None,
            "route": trace.route.__dict__ if trace.route else None, "p0": trace.p0, "p0_reason": trace.p0_reason,
            "llm": trace.llm, "llm_status": trace.llm_status, "guard": trace.guard,
            "final_branch": trace.final_branch, "final": final, "seconds": trace.seconds, "steps": trace.steps,
            "read": {"changes": trace.extra.get("read_changes", []), "unknown": trace.extra.get("unread_words", []),
                     "p0_confidence": trace.extra.get("p0_confidence")},
            **({"intent": trace.extra.get("intent_view"), "intent_llm": trace.extra.get("intent_llm")}
               if "intent_view" in trace.extra else {})}


def load_trust(path: Optional[Path] = None) -> TrustTable:
    return TrustTable.load(path or TRUST_PATH)


# ---- building and running -------------------------------------------------------------------

# LoRA on the default model (llm/finetune.py), trained on the 21-example prompt. internal_test,
# router, after merging hieple241's solvers (f982010): 0.9221; the earlier adapter 0.913 before
# the merge. Validation is no longer a clean measure: hieple241 tuned solvers on it.
DEFAULT_LORA = CHECKPOINTS / "finetune-20261102T021257Z"


def adapter(name: str, lora_path: Optional[Path]) -> Optional[str]:
    """The adapter to merge into model `name`, or None for the base model.

    The default adapter goes with the default model only, and only when it is on this
    machine (checkpoints are not in git). An adapter named explicitly is always passed
    on, so a wrong path fails loudly.
    """
    if lora_path is None:
        return None
    if Path(lora_path) == DEFAULT_LORA and (name != DEFAULT_MODEL or not DEFAULT_LORA.exists()):
        if name == DEFAULT_MODEL:
            print(f"[LLM] default LoRA adapter {DEFAULT_LORA} not found: base model")
        return None
    return str(lora_path)


def load_model(name: str = DEFAULT_MODEL, lora_path: Optional[Path] = DEFAULT_LORA,
               backend: str = DEFAULT_BACKEND, vllm_url: Optional[str] = None) -> LocalModel:
    """Load the model once (a LoRA adapter merged in, if given); pass it to build_pipeline to reuse it."""
    model = LocalModel(**MODELS[name], lora_path=adapter(name, lora_path),
                       backend=backend, vllm_url=vllm_url)
    model.load()
    return model


def build_pipeline(set_dir: Path = TRAIN_DIR, policy: str = "router", model: Optional[LocalModel] = None,
                   lora_path: Optional[Path] = DEFAULT_LORA, model_name: str = DEFAULT_MODEL,
                   backend: str = DEFAULT_BACKEND, vllm_url: Optional[str] = None,
                   use_micro_canonicalizer: bool = False) -> Pipeline:
    """A pipeline for one question-set folder (rulebook.md, calendar.csv, data/<shop>/).

    The set's own rulebook and calendar are used, so a new set with new shops runs
    the same way. Without `model`, the default model is loaded unless policy is p0_only.
    """
    set_dir = Path(set_dir)
    parser = None
    if policy != "p0_only":
        if model is None:
            model = load_model(model_name, lora_path=lora_path, backend=backend, vllm_url=vllm_url)
        parser = QueryParser(model, load_rules(str(set_dir / "rulebook.md")), ExampleStore.load())
    return Pipeline(str(set_dir / "calendar.csv"), load_trust(), parser, policy, data_dir=set_dir / "data",
                    arbiter=Arbiter.load(), llm_trust=LLMTrust.load(),
                    use_micro_canonicalizer=use_micro_canonicalizer)


def read_questions(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


_QUEUE = threading.local()  # seconds the question on this thread waited for the shared lock
WORKERS = 8  # questions in flight on a vLLM server: 8 at once took ~0.6 s each, one at a time ~4.7 s


def _prefetch_rewrites(pipeline: Pipeline, questions: list[dict[str, Any]]) -> None:
    """With the served micro-LLM, rewrite the doubtful questions before answering, many at once.

    P0 runs one question at a time; a rewrite asked from inside it (~1-3 s) would hold up every
    other worker. Answers do not change: P0 reads the same rewrite, from the cache.
    """
    if not getattr(getattr(pipeline, "p0", None), "use_micro_canonicalizer", False) or not os.environ.get("DATAMATE_CANON_URL"):
        return
    from datamate.llm.canonicalizer import prefetched, prefetch
    started, wall = time.perf_counter(), time.time()
    count = prefetch(question["question"] for question in questions)
    # with batching, a question's time runs from when it enters its batch (Docker guide §3.3)
    pipeline.batch_started.update({text: wall for text in prefetched(question["question"] for question in questions)})
    print(f"micro-LLM rewrites ahead: {count} questions in {time.perf_counter() - started:.0f}s", flush=True)


def answer_all(pipeline: Pipeline, questions: list[dict[str, Any]], workers: int = 1):
    """(final, trace), or the exception it raised, for each question in order.

    With a vLLM server (backend vllm_api) and workers > 1, up to `workers` questions are in
    flight: one at a time does P0, workspaces and DuckDB (none of them is shared safely
    between threads), the others wait on the server. Any other backend answers one by one.
    """
    model = pipeline.parser.model if pipeline.parser else None
    _prefetch_rewrites(pipeline, questions)

    def attempt(question: dict[str, Any]):
        try:
            return pipeline.answer(question)
        except Exception as error:
            return error

    if workers <= 1 or model is None or model.active_backend != "vllm_api":
        for question in questions:
            yield attempt(question)
        return
    lock = threading.Lock()

    def locked(question: dict[str, Any]):
        queued = time.perf_counter()
        with lock:
            _QUEUE.waited = time.perf_counter() - queued  # Pipeline.answer puts it in the trace
            return attempt(question)

    model.outside = lock
    try:
        with ThreadPoolExecutor(workers) as pool:
            yield from pool.map(locked, questions)
    finally:
        model.outside = None


def write_submission(pipeline: Pipeline, questions: list[dict[str, Any]], out: Path,
                     progress_every: int = 25, workers: int = 1, log_dir: Optional[Path] = None) -> Counter:
    """Answer every question; one {"id","type","answer"} line each in `out` (submission_line).

    Each answer is written and flushed as soon as it is known. With `log_dir` (the contest's
    /result/logs), one record per question goes to log_dir/questions.jsonl (question_log.py:
    id, answer, elapsed_ms, thinking, code / inputs / output) and the pipeline trace to
    log_dir/trace.jsonl; without it the trace goes to <out>.log.jsonl. A failure on one
    question writes an abstain for it and the run continues.
    """
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if log_dir is not None:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
    trace_path = Path(log_dir) / "trace.jsonl" if log_dir is not None else out.with_suffix(".log.jsonl")
    records = (Path(log_dir) / "questions.jsonl").open("w", encoding="utf-8") if log_dir is not None else None
    counts, started, run = Counter(), time.perf_counter(), current()
    with out.open("w", encoding="utf-8") as answers, trace_path.open("w", encoding="utf-8") as log:
        for index, (question, result) in enumerate(zip(questions, answer_all(pipeline, questions, workers)), start=1):
            if isinstance(result, Exception):  # one broken question must not stop the submission
                final = {"id": question["id"], "type": "abstain"}
                row = {"id": question["id"], "business_id": question.get("business_id"),
                       "error": f"{type(result).__name__}: {result}", "final": final}
                if run is not None:
                    run.question(row)  # an answered question logs itself (Pipeline.answer)
                calls, elapsed_ms, branch = {}, 0, "error"
            else:
                final, trace = result
                row = trace_row(question, final, trace)
                calls, elapsed_ms, branch = trace.extra.get("calls", {}), trace.extra.get("elapsed_ms", 0), trace.final_branch
            answers.write(json.dumps(submission_line(final), ensure_ascii=False) + "\n")
            answers.flush()
            log.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            log.flush()
            if records is not None:
                records.write(json.dumps(log_record(question["id"], final, calls, elapsed_ms, branch),
                                         ensure_ascii=False, default=str) + "\n")
                records.flush()
            counts[final.get("type")] += 1
            if progress_every and (index % progress_every == 0 or index == len(questions)):
                print(f"{index}/{len(questions)} {dict(counts)} {time.perf_counter() - started:.0f}s", flush=True)
    if records is not None:
        records.close()
    if run is not None:
        run.metric(submission=str(out), answer_types=dict(counts))
    return counts


def submission_line(final: dict[str, Any]) -> dict[str, Any]:
    """One line of submission.jsonl: id, type and answer always present, as in the train answers
    ("answer": null for unanswerable and abstain)."""
    line = {"id": final.get("id"), "type": final.get("type"), "answer": final.get("answer")}
    return {**line, **{k: v for k, v in final.items() if k not in line}}


def stages(final: dict[str, Any], trace: Trace) -> dict[str, Any]:
    """What each stage of the diagram did for one question, in order (for ask.py and the notebook)."""
    llm = trace.llm or {}
    return {
        "1 câu đã chuẩn hoá": trace.normalized,
        "2 kỳ hỏi": trace.time.__dict__ if trace.time else None,
        "3 router": trace.route.__dict__ if trace.route else None,
        "4a P0": {"answer": trace.p0, "reason": trace.p0_reason},
        "4b LLM spec": llm.get("raw"),
        "4b sửa spec": llm.get("repairs"),
        "5 tính toán": trace.llm_status,
        "6 verifier": trace.guard,
        "7 nhánh trả lời": trace.final_branch,
        "đáp án": final,
        "giây": trace.seconds,
        "giây theo bước": trace.steps,
    }
