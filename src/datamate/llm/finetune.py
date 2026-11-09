"""Training data for a LoRA on the parser: train specs that gave the right answer.

Data comes from a train llm_first run only (the shops of the train split), so the
held-out splits stay unseen. Two sources:

* verified: the questions where the LLM's own spec was scored correct;
* rescued: the questions it got wrong or abstained on, re-asked with sampling
  (rejection sampling); the first sampled spec whose executed answer is correct is
  kept, unless it is a likely false positive: a yes/no or zero answer, which wrong
  specs also hit, or a spec whose metric or operation does not fit the question.

Each kept question may add one paraphrase ("doanh thu" -> "doanh số"...) with the same
spec, so the model does not tie a spec to one wording. Each example is the exact
prompt the pipeline sends (system prompt, schema, rules, retrieved examples) and the
spec as the reply; scripts/train_unsloth_lora.py trains on the reply only.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Iterable, Optional

from datamate.engine_core.temporal import TemporalEngine
from datamate.engine.query_engine import execute_spec
from datamate.evaluation.scoring import score_answer
from datamate.guard.answer_guard import check
from datamate.ingest.semantic_layer import get_layer
from datamate.ingest.workspace import load_lab_workspace
from datamate.llm.examples import compact
from datamate.llm.query_parser import QueryParser, extract_json, layer_tables, repair_spec, user_prompt
from datamate.llm.query_spec import parse_spec
from datamate.question.normalizer import fold, fold_tokens

CANDIDATES = 12  # sampled specs per missed question, at most
BATCH = 3        # sampled together: ~5k-token prompts, so a larger batch spills out of 16 GB VRAM and crawls
VERIFIED_KEPT = 600  # verified examples kept beside every rescued one (training time is per example)
# Same-meaning wordings of shop questions, one swapped per paraphrase.
PARAPHRASES = (("mặt hàng", "sản phẩm"), ("sản phẩm", "món"), ("doanh thu", "doanh số"), ("thu về", "kiếm được"),
               ("khách hàng", "khách"), ("hôm qua", "bữa qua"), ("tuần trước", "tuần rồi"),
               ("tháng trước", "tháng rồi"), ("nhiều nhất", "cao nhất"))
RANKING_OPERATIONS = {"argmax", "argmin", "top_k", "list_items", "table"}
DEBT_METRIC_PREFIX = "debt"
REVENUE_WORDS = ("doanh thu", "doanh so", "thu ve", "tien ban", "ban duoc bao nhieu tien")


def reply(spec: dict[str, Any]) -> str:
    """The reply the model is taught: the spec as one JSON object."""
    return json.dumps(compact(spec), ensure_ascii=False)


def verified_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Trace rows where the LLM's own answer was correct and its spec is clean."""
    kept = []
    for row in rows:
        llm = row.get("llm") or {}
        if not isinstance(llm.get("raw"), dict) or llm.get("errors"):
            continue
        if score_answer(row.get("llm_prediction") or {}, row["truth"])[1] == "correct":
            kept.append(row)
    return kept


def rescue_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Trace rows the LLM was asked and did not get right, with an answer worth rescuing."""
    kept = []
    for row in rows:
        if row.get("llm") is None:
            continue
        if score_answer(row.get("llm_prediction") or {}, row["truth"])[1] == "correct":
            continue
        if worth_rescuing(row["truth"]):
            kept.append(row)
    return kept


def worth_rescuing(truth: dict[str, Any]) -> bool:
    """A yes/no or zero answer is hit by wrong specs too often to trust a sampled match."""
    value = truth.get("answer", truth.get("value"))
    return truth.get("type") not in ("boolean", "abstain") and value not in (0, 0.0, None, [], "")


def fits_question(question: str, spec: dict[str, Any]) -> bool:
    """False when the spec's metric or operation contradicts the question's own words.

    Compared on folded words, so "nợ" and "no", "nhất" and "nhat" read the same.
    "ít nhất" is a threshold ("ít nhất 3 đơn"), not a ranking.
    """
    folded = " ".join(fold_tokens(question))
    words = set(folded.split())
    metric = str((spec.get("measure") or {}).get("metric") or "")
    operation = str(spec.get("operation") or "")
    if "nhat" in words and "it nhat" not in folded and "toi thieu" not in folded:
        if operation not in RANKING_OPERATIONS:
            return False
    if "no" in words and not any(w in folded for w in REVENUE_WORDS) and metric:
        if not metric.startswith(DEBT_METRIC_PREFIX):
            return False
    if "het han" in folded and metric and not any(k in metric for k in ("expir", "stock", "lot")):
        return False
    return True


def paraphrase(question: str, spec: dict[str, Any]) -> Optional[str]:
    """The question with one wording swapped, or None; never a word the spec copies from it."""
    copied = fold(json.dumps(spec, ensure_ascii=False))
    for source, target in PARAPHRASES:
        if source in question and fold(source) not in copied:
            return question.replace(source, target, 1)
        upper = source[0].upper() + source[1:]
        if upper in question and fold(source) not in copied:
            return question.replace(upper, target[0].upper() + target[1:], 1)
    return None


class Rescuer:
    """Builds the pipeline's prompt for a train question and samples specs for it."""

    def __init__(self, parser: QueryParser, calendar_path: str, data_dir: Path, candidates: int = CANDIDATES):
        self.parser, self.data_dir, self.candidates = parser, data_dir, candidates
        self.engine = TemporalEngine(calendar_path)

    def messages(self, question: dict[str, Any], normalized: str) -> tuple[list[dict[str, str]], Any, Any]:
        ws = load_lab_workspace(question["business_id"], self.data_dir)
        layer = get_layer(ws)
        prompt = user_prompt(layer, normalized, question["as_of_date"], self.parser.rules, self.parser.examples)
        return [{"role": "system", "content": self.parser.system}, {"role": "user", "content": prompt}], layer, ws

    def correct(self, text: str, question: dict[str, Any], truth: dict[str, Any], layer: Any, ws: Any) -> Optional[dict]:
        raw, _ = repair_spec(extract_json(text))
        if not isinstance(raw, dict) or not fits_question(question["question"], raw):
            return None
        spec, errors = parse_spec(raw, layer_tables(layer))
        if spec is None or errors:
            return None
        try:
            prediction, _ = execute_spec(question, spec, ws, self.engine)
            prediction, verdict = check(prediction, question["question"], ws)
        except Exception:
            return None
        if verdict != "ok" or score_answer(prediction, truth)[1] != "correct":
            return None
        return raw

    def rescue(self, question: dict[str, Any], normalized: str, truth: dict[str, Any]) -> Optional[dict[str, Any]]:
        messages, layer, ws = self.messages(question, normalized)
        for start in range(0, self.candidates, BATCH):
            for text in self.parser.model.sample(messages, min(BATCH, self.candidates - start)):
                raw = self.correct(text, question, truth, layer, ws)
                if raw is not None:
                    return {"messages": messages, "reply": reply(raw), "spec": raw}
        return None


def training_set(verified: list[dict[str, Any]], rescued: list[dict[str, Any]], seed: int = 0) -> list[dict[str, Any]]:
    """Every rescued example and a fixed random subset of the verified ones."""
    rng = random.Random(seed)
    return rescued + rng.sample(verified, min(VERIFIED_KEPT, len(verified)))
