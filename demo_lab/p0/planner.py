"""The P0 planner with the lab's additions in front of it; app/ code is used unchanged.

Order per question: optional question normalisation (demo_lab/question/normalizer.py),
then the view solvers (demo_lab/p0/view_solvers.py), then app.planner.SemanticPlanner.
View answers pass through the planner's own type and sanity guard.
"""

from __future__ import annotations

from typing import Any, Optional

from app.planner import SemanticPlanner, detect_expected_type
from app.temporal import TemporalEngine

PlannerResult = tuple[str, Any, float, Optional[str]]


class LabPlanner:
    """Drop-in replacement for SemanticPlanner.plan_and_execute in lab runs."""

    def __init__(self, temporal_engine: Optional[TemporalEngine] = None,
                 use_view_solvers: bool = True, normalize_questions: bool = False):
        self.planner = SemanticPlanner(temporal_engine)
        self.temporal_engine = self.planner.temporal_engine
        self.use_view_solvers = use_view_solvers
        self.normalize_questions = normalize_questions

    def plan_and_execute(self, question: str, as_of_date: str, ws: Any) -> PlannerResult:
        if self.normalize_questions:
            from demo_lab.question.normalizer import normalize_question, shop_vocabulary
            question = normalize_question(question, protected=shop_vocabulary(ws)).text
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
        return self.planner.plan_and_execute(question, as_of_date, ws)
