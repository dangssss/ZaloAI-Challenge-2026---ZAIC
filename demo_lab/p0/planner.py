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
            from demo_lab.p0.view_solvers import solve
            result = solve(question, as_of_date, ws, self.temporal_engine)
            if result:
                # Same type/sanity guard the planner applies to its own solvers.
                return self.planner._enforce_type_guard(*result, detect_expected_type(question), ws, question)
        return self.planner.plan_and_execute(question, as_of_date, ws)
