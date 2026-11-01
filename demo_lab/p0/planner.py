"""The P0 planner with the lab's additions in front of it; app/ code is used unchanged.

Answers that contradict the question are withheld (demo_lab/p0/intent.py).

Order per question: optional question normalisation (demo_lab/question/normalizer.py),
then the view solvers (demo_lab/p0/view_solvers.py), then app.planner.SemanticPlanner.
View answers pass through the planner's own type and sanity guard.

The router trusts a P0 answer by the solver that gave it, read from the planner's reason.
Some planner branches give no reason; for those the reason becomes the branch's own
section comment ("# E0. Average Order Revenue ..."), found from the line that set the
answer (line numbers only; the planner's values are never touched). Each branch then earns its own trust instead of sharing one "no reason" entry.
"""

from __future__ import annotations

import inspect
import re
import sys
from typing import Any, Optional

from app.planner import SemanticPlanner, detect_expected_type
from app.temporal import TemporalEngine
from demo_lab.p0.intent import contradiction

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
                 use_view_solvers: bool = True, normalize_questions: bool = False):
        self.planner = SemanticPlanner(temporal_engine)
        self.temporal_engine = self.planner.temporal_engine
        self.use_view_solvers = use_view_solvers
        self.normalize_questions = normalize_questions
        self.sections = planner_sections()
        self.sets, self.clears = answer_lines()

    def plan_and_execute(self, question: str, as_of_date: str, ws: Any) -> PlannerResult:
        if self.normalize_questions:
            from demo_lab.question.normalizer import normalize_question, shop_vocabulary
            question = normalize_question(question, protected=shop_vocabulary(ws)).text
        answer_type, value, confidence, reason = self._answer(question, as_of_date, ws)
        why = contradiction(question, answer_type, reason)
        if why:  # the branch answered another question than the one asked (p0/intent.py)
            return "abstain", None, 0.0, f"intent {why}: {reason}"
        return answer_type, value, confidence, reason

    def _answer(self, question: str, as_of_date: str, ws: Any) -> PlannerResult:
        if self.use_view_solvers:
            from demo_lab.p0.percent_solvers import solve as solve_percents
            from demo_lab.p0.ranking_solvers import solve as solve_rankings
            from demo_lab.p0.share_solvers import solve as solve_shares
            from demo_lab.p0.view_solvers import solve
            # §3 rankings and §2/§3 clock questions have exact rulebook definitions:
            # a deterministic answer beats a model guess whenever both are possible.
            ranked = solve_rankings(question, as_of_date, ws, self.temporal_engine)
            if ranked:
                return self.planner._enforce_type_guard(*ranked, detect_expected_type(question), ws, question)
            # §1/§3/§6 shares (category, active ingredient, prescription, channel,
            # payment, customer group, loyalty) are one measure over another; the
            # denominator is always the whole shop's revenue in the same period.
            shared = solve_shares(question, as_of_date, ws, self.temporal_engine)
            if shared:
                return self.planner._enforce_type_guard(*shared, "percent", ws, question)
            # §1/§2/§5 percentage families (price windows, shift gaps, period changes)
            # are ratios of two defined measures; P0 otherwise answers them as a
            # plain number and the type guard has to abstain.
            percent = solve_percents(question, as_of_date, ws, self.temporal_engine)
            if percent:
                return self.planner._enforce_type_guard(*percent, "percent", ws, question)
            result = solve(question, as_of_date, ws, self.temporal_engine)
            if result:
                # Same type/sanity guard the planner applies to its own solvers.
                return self.planner._enforce_type_guard(*result, detect_expected_type(question), ws, question)
        return self._planner_answer(question, as_of_date, ws)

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
