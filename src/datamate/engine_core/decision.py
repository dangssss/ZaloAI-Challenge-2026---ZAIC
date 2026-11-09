from typing import Any, Dict, Optional
from datamate.engine_core.output import OutputFormatter
from datamate.engine_core.config import CONFIDENCE_THRESHOLD, ENABLE_ABSTAIN

# Calibrated Risk Thresholds per Answer Type
# Under PA = (+1)*p + (-1)*(1-p), Expected Value EV = 2p - 1.
# Low-variance categories (date, string, unanswerable) have high reliability,
# while arithmetic categories require tighter thresholds to avoid -1 penalties.
TYPE_CALIBRATED_THRESHOLDS = {
    "date": 0.60,
    "string": 0.65,
    "unanswerable": 0.65,
    "boolean": 0.70,
    "number": 0.85,
    "percent": 0.82,
    "list": 0.85,
    "table": 0.85,
}

class DecisionController:
    def __init__(self, default_threshold: float = CONFIDENCE_THRESHOLD):
        self.default_threshold = default_threshold
        self.type_thresholds = TYPE_CALIBRATED_THRESHOLDS

    def get_threshold(self, answer_type: str) -> float:
        return self.type_thresholds.get(answer_type, self.default_threshold)

    def decide(
        self,
        question_id: str,
        answer_type: str,
        raw_val: Any,
        confidence: float,
        reason: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Enforces Risk-Calibrated decision:
        If confidence < effective_threshold and ENABLE_ABSTAIN is True, abstain (0 points)
        instead of risking -1 point penalty!
        """
        if answer_type == "abstain":
            return OutputFormatter.format(question_id, "abstain", None)

        effective_threshold = self.get_threshold(answer_type)

        if ENABLE_ABSTAIN and confidence < effective_threshold:
            return OutputFormatter.format(question_id, "abstain", None)

        return OutputFormatter.format(question_id, answer_type, raw_val, reason)
