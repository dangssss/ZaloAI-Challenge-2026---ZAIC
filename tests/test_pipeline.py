"""Router trust table, rulebook retrieval, spec repair and the answer guard."""

import tempfile
import unittest
from unittest import mock
from pathlib import Path

from datamate.guard.answer_guard import check
from datamate.llm.query_parser import extract_json, repair_spec
from datamate.guard.router import TrustTable, route, signature
from datamate.llm.rulebook import parse_rulebook, relevant_rules

RULEBOOK = """## 1. Đơn hàng
| Luật | Mặc định |
|---|---|
| Số đơn | chỉ tính đơn **không huỷ**, không trả |
## 6. Theo ngành
### Vật liệu xây dựng
| Luật | Mặc định |
|---|---|
| Giao nhiều đợt | mỗi đợt của mỗi đơn tính một đợt |
## 7. Không trả lời được
- Kỳ nằm hoàn toàn ngoài dữ liệu thì không trả lời được.
"""


def _record(reason, kind, status):
    return {"prediction": {"type": kind, "answer": 1}, "reason": reason, "status": status}


class RouterTests(unittest.TestCase):
    def test_signature_drops_numbers_and_quoted_names(self):
        self.assertEqual(signature("Staff revenue NV001 = 1200000", "number"), "number:staff revenue nv#")
        self.assertEqual(signature("Top seller 'Cà phê sữa' tháng 3", "string"), "string:top seller thang #")

    def test_trusted_solver_keeps_p0_and_others_go_to_llm(self):
        records = [_record("staff revenue", "number", "correct")] * 19 + [_record("staff revenue", "number", "incorrect")]
        records += [_record("customer rank", "string", "incorrect")] * 5 + [_record("customer rank", "string", "correct")] * 5
        trust = TrustTable.learn(records)
        p0 = {"type": "number", "answer": 5}
        self.assertEqual(route(p0, "staff revenue", trust, None, True).branch, "p0")
        self.assertEqual(route({"type": "string", "answer": "A"}, "customer rank", trust, None, True).branch, "llm")
        self.assertEqual(route(p0, "staff revenue", trust, "outside data", True).branch, "unsupported")


def _toy_planner(x):
    answer_type = "abstain"
    # A1. First branch ("một")
    if answer_type == "abstain" and x == 1:
        answer_type = "number"
    # B2. Second branch (hai)
    if answer_type == "abstain" and x == 2:
        try:
            answer_type, value = "percent", 1 / 0
        except ZeroDivisionError:
            pass
    if answer_type == "abstain" and x == 2:
        answer_type, value = "percent", 3
    return answer_type


class TieredTests(unittest.TestCase):
    def test_tiered_needs_a_higher_p0_precision(self):
        records = [_record("staff revenue", "number", "correct")] * 19 + [_record("staff revenue", "number", "incorrect")]
        trust = TrustTable.learn(records)  # 95 % right
        p0 = {"type": "number", "answer": 5}
        self.assertEqual(route(p0, "staff revenue", trust, None, True).branch, "p0")
        self.assertEqual(route(p0, "staff revenue", trust, None, True, trust_min=0.98).branch, "llm")

    def test_llm_gate_holds_back_statuses_right_too_rarely(self):
        from datamate.guard.llm_trust import LLMTrust
        def row(status, answer, truth):
            return {"llm": {}, "llm_status": status, "llm_prediction": {"type": "number", "answer": answer},
                    "truth": {"type": "number", "answer": truth}}
        rows = [row("dpc:value:revenue", 1, 1)] * 9 + [row("dpc:value:revenue", 2, 1)]
        rows += [row("dpc:value:gross_profit", 1, 1)] * 3 + [row("dpc:value:gross_profit", 2, 1)] * 3
        rows += [row("sql:value", 2, 1)] * 2  # too rare to judge
        trust = LLMTrust.learn(rows)
        self.assertTrue(trust.passes("dpc:value:revenue"))         # 0.9
        self.assertFalse(trust.passes("dpc:value:gross_profit"))   # 0.5
        self.assertTrue(trust.passes("sql:value"))
        self.assertTrue(trust.passes("never seen"))


class AdapterTests(unittest.TestCase):
    def test_default_adapter_only_with_the_default_model_and_when_present(self):
        from unittest import mock
        from datamate import pipeline
        with mock.patch.object(pipeline, "DEFAULT_LORA", Path("no/such/adapter")):
            self.assertIsNone(pipeline.adapter(pipeline.DEFAULT_MODEL, pipeline.DEFAULT_LORA))
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(pipeline, "DEFAULT_LORA", Path(folder)):
            self.assertEqual(pipeline.adapter(pipeline.DEFAULT_MODEL, Path(folder)), str(Path(folder)))
            other = next(name for name in pipeline.MODELS if name != pipeline.DEFAULT_MODEL)
            self.assertIsNone(pipeline.adapter(other, Path(folder)))
        self.assertIsNone(pipeline.adapter(pipeline.DEFAULT_MODEL, None))
        self.assertEqual(pipeline.adapter(pipeline.DEFAULT_MODEL, Path("my/adapter")), str(Path("my/adapter")))


class BranchNameTests(unittest.TestCase):
    def _branch(self, x):
        import sys

        from datamate.solvers.planner import AnsweringLine, answer_lines, planner_sections, section_at
        tracer = AnsweringLine(_toy_planner.__code__, *answer_lines(_toy_planner))
        sys.settrace(tracer)
        try:
            answer = _toy_planner(x)
        finally:
            sys.settrace(None)
        return answer, section_at(planner_sections(_toy_planner), tracer.line)

    def test_sections_are_read_from_the_comments(self):
        from datamate.solvers.planner import planner_sections
        self.assertEqual([title for _, title in planner_sections(_toy_planner)], ["A1. First branch", "B2. Second branch"])

    def test_the_branch_that_set_the_answer_is_named(self):
        self.assertEqual(self._branch(1), ("number", "A1. First branch"))
        self.assertEqual(self._branch(2), ("percent", "B2. Second branch"))  # the failed try is skipped
        self.assertEqual(self._branch(3), ("abstain", None))

    def test_each_branch_gets_its_own_signature(self):
        self.assertNotEqual(signature("planner E0. Average Order Revenue", "number"),
                            signature("planner E5. Total Revenue", "number"))


class RulebookTests(unittest.TestCase):
    def test_rows_and_bullets_with_their_section(self):
        rules = parse_rulebook(RULEBOOK)
        self.assertEqual([r.name for r in rules], ["Số đơn", "Giao nhiều đợt", ""])
        self.assertEqual(rules[1].section, "6. Theo ngành / Vật liệu xây dựng")

    def test_industry_rule_reaches_a_question_about_it(self):
        rules = tuple(parse_rulebook(RULEBOOK))
        self.assertEqual(relevant_rules("tháng 3 xe giao mấy đợt hàng", rules, 1)[0].name, "Giao nhiều đợt")


class SpecRepairTests(unittest.TestCase):
    def test_first_object_of_a_reply_with_two(self):
        self.assertEqual(extract_json('ok {"a": 1} {"b": 2}'), {"a": 1})

    def test_slips_with_one_reading_are_fixed(self):
        spec, notes = repair_spec({"measure": {"agg": "count", "column": "order_id"}, "source": "order_lines",
                                   "as_of": "hết hôm nay", "filter": {"column": "shift", "value": "sáng"},
                                   "operation": "argmax", "answer_type": "list", "group_by": "staff"})
        self.assertEqual(spec["measure"], {"metric": "order_count"})
        self.assertEqual(spec["as_of"], {"text": "hết hôm nay"})
        self.assertEqual(spec["filters"], [{"column": "shift", "value": "sáng"}])
        self.assertEqual(spec["answer_type"], "string")
        self.assertTrue(notes)

    def test_malformed_output_never_raises(self):
        junk = [None, 3, "x", [], [1, 2], {"a": 1}, {"text": [1]}]
        keys = ["measure", "source", "as_of", "periods", "filter", "operation", "answer_type", "compare", "group_by"]
        base = {"source": "order_lines", "measure": {"agg": "count", "column": "order_id"}, "operation": "argmax"}
        for key in keys:
            for value in junk:
                repair_spec({**base, key: value})
        for column in ([1], ["a", "b"], {"x": 1}, None, 5):
            repair_spec({**base, "measure": {"agg": "count", "column": column}})
            repair_spec({**base, "measure": {"agg": ["count"], "column": column}})

    def test_two_values_of_one_column_become_a_list(self):
        spec, notes = repair_spec({"operation": "value", "answer_type": "number", "source": "order_lines",
                                   "measure": {"metric": "revenue"}, "periods": [{"text": "tháng 3/2026"}],
                                   "filters": [{"column": "payment", "value": "COD"}, {"column": "staff", "value": "An"},
                                               {"column": "payment", "value": "chuyển khoản"}]})
        self.assertEqual((spec["operation"], spec["answer_type"]), ("list_values", "list"))
        self.assertEqual(spec["series"], [[{"column": "payment", "value": "COD"}],
                                          [{"column": "payment", "value": "chuyển khoản"}]])
        self.assertEqual(spec["filters"], [{"column": "staff", "value": "An"}])
        self.assertIn("same-column filters->series", notes)

    def test_raw_table_aggregations_are_left_alone(self):
        spec, _ = repair_spec({"source": "raw_giao", "measure": {"agg": "count", "column": "ma_don"}})
        self.assertEqual(spec["measure"], {"agg": "count", "column": "ma_don"})


class EngineFeedbackTests(unittest.TestCase):
    SPEC = ('{"answer_type": "number", "operation": "value", "source": "order_lines", '
            '"measure": {"metric": "revenue"}, "periods": [{"text": "tháng 3/2026"}]}')

    def test_failures_a_rewrite_can_fix_get_a_note(self):
        from datamate.llm.query_parser import engine_feedback
        for status in ("product_unresolved", "customer_key_unresolved", "product_ambiguous", "period_unresolved",
                       "period_missing", "metric_debt_outstanding_filters_unsupported", "measure_x_unsupported",
                       "group_staff_revenue_unsupported", "no_date_column", "rulebook:product_unresolved"):
            with self.subTest(status):
                note = engine_feedback(status)
                self.assertIsNotNone(note)
                self.assertIn(status.split(":")[-1], note)

    def test_failures_about_the_data_are_left_alone(self):
        from datamate.llm.query_parser import engine_feedback
        for status in ("not_recorded", "outside_data", "no_value", "share_of_zero", "change_from_zero",
                       "lots_unsupported", "debt_payments_not_recorded", "dpc_divergence:pandas=1 sql=2",
                       "unanswerable_spec", "invalid_spec", "llm_error:ValueError", "dpc:value:revenue",
                       "rulebook:no_value", "rulebook:not_recorded"):
            with self.subTest(status):
                self.assertIsNone(engine_feedback(status))

    def test_revise_shows_the_model_its_answer_and_the_error(self):
        from types import SimpleNamespace

        from datamate.llm.query_parser import QueryParser

        class Model:
            def __init__(self):
                self.calls = []

            def generate(self, messages):
                self.calls.append(list(messages))
                return EngineFeedbackTests.SPEC, 100, 10, 1.0

        layer = SimpleNamespace(views={"order_lines": ["order_id", "order_date", "product", "amount"]},
                                profile=SimpleNamespace(own_tables=lambda: []))
        model = Model()
        parser = QueryParser(model, ())
        parsed = {"spec": object(), "raw_text": "first reply", "messages": [{"role": "user", "content": "q"}],
                  "output_tokens": 10, "latency_seconds": 1.0, "retried": False, "revised": None}
        self.assertIsNone(parser.revise(layer, parsed, "no_value"))
        revised = parser.revise(layer, parsed, "product_unresolved")
        self.assertEqual(len(model.calls), 1)
        self.assertEqual([m["role"] for m in model.calls[0]], ["user", "assistant", "user"])
        self.assertEqual(model.calls[0][1]["content"], "first reply")
        self.assertIn("product_unresolved", model.calls[0][2]["content"])
        self.assertIsNotNone(revised["spec"])
        self.assertEqual((revised["revised"], revised["output_tokens"], revised["latency_seconds"]),
                         ("product_unresolved", 20, 2.0))

    def test_invalid_spec_is_retried_up_to_the_repair_limit(self):
        from types import SimpleNamespace
        from unittest import mock

        from datamate.llm import query_parser
        from datamate.llm.query_parser import QueryParser

        class Model:
            def __init__(self, replies):
                self.replies, self.calls = list(replies), 0

            def generate(self, messages):
                self.calls += 1
                return self.replies.pop(0), 100, 10, 1.0

        layer = SimpleNamespace(views={"order_lines": ["order_id", "order_date", "product", "amount"]},
                                profile=SimpleNamespace(own_tables=lambda: [], data_start="2025-01-01",
                                                        data_end="2025-12-31", shop_id="s"))
        with mock.patch.object(query_parser, "user_prompt", lambda *a: "q"):
            model = Model(["no json", "no json", EngineFeedbackTests.SPEC])
            parsed = QueryParser(model, ()).parse(layer, "q", "2025-12-31")
            self.assertEqual(model.calls, 3)
            self.assertIsNotNone(parsed["spec"])
            model = Model(["no json"] * 10)
            parsed = QueryParser(model, ()).parse(layer, "q", "2025-12-31")
            self.assertEqual(model.calls, 1 + query_parser.REPAIR_TRIES)
            self.assertIsNone(parsed["spec"])

def _row(shop, question, spec, status="correct", branch="llm", errors=()):
    return {"business_id": shop, "question": question, "status": status, "final_branch": branch,
            "llm": {"raw": spec, "errors": list(errors)}}


REVENUE = {"answer_type": "number", "operation": "value", "source": "order_lines", "measure": {"metric": "revenue"},
           "periods": [{"text": "tháng 3/2026"}], "filters": [], "reason": None}
CANCELLED = {"answer_type": "number", "operation": "value", "source": "order_lines",
             "measure": {"metric": "cancelled_order_count"}, "periods": [{"text": "tháng 2/2026"}]}


class ExampleTests(unittest.TestCase):
    def _store(self):
        from datamate.llm.examples import ExampleStore, verified_examples
        rows = [_row("a", "Tháng 3/2026 doanh thu bao nhiêu?", REVENUE),
                _row("b", "Doanh thu tháng 4/2026 là bao nhiêu?", {**REVENUE, "periods": [{"text": "tháng 4/2026"}]}),
                _row("c", "Tháng 5/2026 doanh thu được bao nhiêu?", REVENUE),
                _row("b", "Tháng 2/2026 bị huỷ mấy đơn?", CANCELLED),
                _row("c", "Tháng 1/2026 huỷ bao nhiêu đơn?", CANCELLED),
                _row("d", "Số đơn huỷ của tháng 6/2026?", CANCELLED),
                _row("a", "Sai rồi doanh thu bao nhiêu?", REVENUE, status="incorrect"),
                _row("a", "Hỏi bảng gốc doanh thu?", {**REVENUE, "source": "raw_giao"}),
                _row("a", "Không trả lời được doanh thu?", {"answerable": False, "answer_type": "unanswerable"}),
                _row("a", "P0 trả lời doanh thu?", REVENUE, branch="p0_fallback")]
        return ExampleStore(verified_examples(rows))

    def test_only_right_llm_specs_on_business_views_are_kept(self):
        store = self._store()
        self.assertEqual(len(store.examples), 6)
        self.assertNotIn("reason", store.examples[0]["spec"])
        self.assertNotIn("filters", store.examples[0]["spec"])

    def test_numbers_are_masked(self):
        from datamate.llm.examples import terms
        self.assertEqual(terms("Tháng 3/2026 doanh thu")[:4], ["thang", "#", "#", "doanh"])

    def test_similar_examples_come_from_other_shops_one_per_shape(self):
        picked = self._store().similar("Tháng 7/2026 doanh thu bao nhiêu?", shop="a")
        self.assertTrue(picked)
        self.assertNotIn("a", [e["business_id"] for e in picked])
        self.assertEqual(picked[0]["spec"]["measure"], {"metric": "revenue"})
        self.assertEqual(len(picked), 2)  # one revenue shape and one cancelled-order shape

    def test_examples_reach_the_prompt(self):
        from types import SimpleNamespace

        from datamate.llm.query_parser import user_prompt
        layer = SimpleNamespace(views={}, profile=SimpleNamespace(own_tables=lambda: [], shop_id="a",
                                                                  data_start="2026-01-01", data_end="2026-06-30"))
        prompt = user_prompt(layer, "Tháng 7/2026 doanh thu bao nhiêu?", "2026-07-31", (), self._store())
        self.assertIn("shop khác", prompt)
        self.assertLess(prompt.index("shop khác"), prompt.index("Hôm nay"))


def _both(p0, llm, truth, reason="planner E5. Total Revenue"):
    number = lambda x: {"type": "number", "answer": x}  # noqa: E731
    return {"p0": number(p0), "llm_prediction": number(llm), "truth": number(truth), "p0_reason": reason}


class ArbiterTests(unittest.TestCase):
    def test_p0_kept_only_where_it_won_most_disagreements(self):
        from datamate.guard.arbiter import Arbiter
        rows = [_both(1, 2, 1)] * 4 + [_both(1, 2, 2)] + [_both(1, 2, 3)] + [_both(5, 5, 5)] * 10
        rows += [_both(1, 2, 2, "planner E0. Average")] * 6
        arbiter = Arbiter.learn(rows)
        p0, llm = {"type": "number", "answer": 7}, {"type": "number", "answer": 8}
        self.assertTrue(arbiter.prefers_p0(p0, llm, "planner E5. Total Revenue"))
        self.assertFalse(arbiter.prefers_p0(p0, llm, "planner E0. Average"))
        self.assertFalse(arbiter.prefers_p0(p0, dict(p0), "planner E5. Total Revenue"))  # they agree
        self.assertFalse(arbiter.prefers_p0(p0, {"type": "abstain"}, "planner E5. Total Revenue"))

    def test_too_few_disagreements_leave_the_llm_answer(self):
        from datamate.guard.arbiter import Arbiter
        arbiter = Arbiter.learn([_both(1, 2, 1)] * 4)
        self.assertFalse(arbiter.prefers_p0({"type": "number", "answer": 7}, {"type": "number", "answer": 8},
                                            "planner E5. Total Revenue"))

    def test_5_layer_dual_track_consensus(self):
        from datamate.guard.arbiter import Arbiter
        rows = [_both(1, 2, 1)] * 6
        arbiter = Arbiter.learn(rows)

        # Tầng 1: Immediate value agreement
        p0 = {"type": "number", "answer": 100}
        llm = {"type": "number", "answer": 100}
        win, reason = arbiter.semantic_cross_check(p0, llm, expected_type="number")
        self.assertEqual(win, p0)
        self.assertEqual(reason, "consensus_p0_llm_agree")

        # Tầng 3: Type Guard disqualification (LLM wrong type)
        llm_list = {"type": "list", "answer": [100]}
        p0_num = {"type": "number", "answer": 100}
        win, reason = arbiter.semantic_cross_check(p0_num, llm_list, expected_type="number")
        self.assertEqual(win, p0_num)
        self.assertEqual(reason, "consensus_p0_by_type")

        # Tầng 4 Case A: V_Hybrid == V_LLM (DuckDB verifies LLM intent, blocks P0)
        p0_diff = {"type": "number", "answer": 500}
        llm_val = {"type": "number", "answer": 350}
        hybrid_val = {"type": "number", "answer": 350}
        win, reason = arbiter.semantic_cross_check(p0_diff, llm_val, hybrid=hybrid_val, expected_type="number")
        self.assertEqual(win, llm_val)
        self.assertEqual(reason, "consensus_hybrid_llm")
        # Arbiter prefers_p0 must be blocked when hybrid agrees with LLM
        self.assertFalse(arbiter.prefers_p0(p0_diff, llm_val, "planner E5. Total Revenue", expected_type="number", hybrid=hybrid_val))

        # Tầng 4 Case B: V_Hybrid == V_P0 (DuckDB verifies P0)
        hybrid_p0 = {"type": "number", "answer": 500}
        win, reason = arbiter.semantic_cross_check(p0_diff, llm_val, hybrid=hybrid_p0, expected_type="number")
        self.assertEqual(win, p0_diff)
        self.assertEqual(reason, "consensus_hybrid_p0")

        # Tầng 5: Zero-Error Shield (3-way total conflict -> Abstain)
        hybrid_other = {"type": "number", "answer": 999}
        win, reason = arbiter.semantic_cross_check(p0_diff, llm_val, hybrid=hybrid_other, expected_type="number")
        self.assertIsNone(win)
        self.assertEqual(reason, "zero_error_shield")



class AnswerGuardTests(unittest.TestCase):
    def test_wrong_type_for_the_question_abstains(self):
        prediction, verdict = check({"id": "q", "type": "number", "answer": 12}, "Ngày nào bán nhiều nhất?", None)
        self.assertEqual(prediction["type"], "abstain")
        self.assertIn("date", verdict)

    def test_unanswerable_passes_untouched(self):
        prediction, verdict = check({"id": "q", "type": "unanswerable"}, "Cửa hàng ở đâu?", None)
        self.assertEqual((prediction["type"], verdict), ("unanswerable", "ok"))


class SchemaGuardTests(unittest.TestCase):
    @staticmethod
    def _profile(descriptions: dict):
        import pandas as pd
        from datamate.ingest.shop_profile import ShopProfile, _profile_table
        raw = pd.DataFrame({name: ["x"] for name in descriptions})
        info, typed = _profile_table("raw_khach", "khach.xlsx", raw, descriptions, documented=True)
        return ShopProfile("demo", "2026-01-01", "2026-03-31", {info.name: info}, {info.name: typed}, {}, True)

    def test_information_the_shop_does_not_record(self):
        from datamate.guard.schema_guard import missing_information
        plain = self._profile({"ten_kh": "tên khách", "sdt": "số điện thoại"})
        self.assertEqual(missing_information("Tháng 3 khách nữ mua bao nhiêu tiền?", plain), "giới tính khách")
        self.assertEqual(missing_information("Có mấy khách ở đường Lê Lợi?", plain), "địa chỉ khách")
        self.assertIsNone(missing_information("Tháng 3 doanh thu bao nhiêu?", plain))

    def test_recorded_information_is_left_to_the_solvers(self):
        from datamate.guard.schema_guard import missing_information
        full = self._profile({"ten_kh": "tên khách", "gt": "giới tính", "dc": "địa chỉ"})
        self.assertIsNone(missing_information("Tháng 3 khách nữ mua bao nhiêu tiền?", full))
        self.assertIsNone(missing_information("Có mấy khách ở đường Lê Lợi?", full))

    def test_hour_and_return_reason(self):
        from datamate.guard.schema_guard import missing_information
        days = self._profile({"ngay_dat": "ngày bán", "ten_kh": "tên khách"})
        timed = self._profile({"gio_ban": "thời điểm đặt đơn (ngày giờ)", "ten_kh": "tên khách"})
        self.assertEqual(missing_information("Tiệm thường đông khách nhất vào mấy giờ?", days), "giờ bán")
        self.assertIsNone(missing_information("Tiệm thường đông khách nhất vào mấy giờ?", timed))
        self.assertEqual(missing_information("Đơn bị trả lại vì lỗi hàng hay vì khách đổi ý nhiều hơn?", days), "lý do huỷ / trả")
        self.assertIsNone(missing_information("Khách trả món qua ví điện tử bao nhiêu đơn?", days))


class FinetuneTests(unittest.TestCase):
    @staticmethod
    def _row(qid, truth, prediction, raw=None, errors=None):
        return {"id": qid, "truth": {"type": "number", "answer": truth},
                "llm_prediction": {"type": prediction[0], "answer": prediction[1]},
                "llm": {"raw": raw if raw is not None else {"operation": "value"}, "errors": errors or []}}

    def test_verified_and_rescue_rows_split_by_the_llm_answer(self):
        from datamate.llm.finetune import rescue_rows, verified_rows
        rows = [self._row("right", 5, ("number", 5)), self._row("wrong", 5, ("number", 6)),
                self._row("abstained", 7, ("abstain", None)), self._row("zero", 0, ("number", 3)),
                self._row("dirty", 5, ("number", 5), errors=["bad column"]),
                {**self._row("p0_only", 5, ("number", 6)), "llm": None}]
        self.assertEqual([r["id"] for r in verified_rows(rows)], ["right"])
        # a zero answer is matched by wrong specs too easily; a row the LLM never saw is not a rescue
        self.assertEqual([r["id"] for r in rescue_rows(rows)], ["wrong", "abstained"])

    def test_sampled_spec_must_fit_the_question_words(self):
        from datamate.llm.finetune import fits_question
        value = {"operation": "value", "measure": {"metric": "revenue"}}
        self.assertFalse(fits_question("Mặt hàng nào bán chạy nhất tháng này?", value))
        self.assertTrue(fits_question("Mặt hàng nào bán chạy nhất tháng này?", {**value, "operation": "argmax"}))
        # "ít nhất 3 đơn" is a threshold, not a ranking
        self.assertTrue(fits_question("Có bao nhiêu khách mua ít nhất 3 đơn?", {**value, "operation": "count_groups"}))
        self.assertFalse(fits_question("Chị Lan còn nợ bao nhiêu?", value))
        self.assertTrue(fits_question("Chị Lan còn nợ bao nhiêu?", {**value, "measure": {"metric": "debt_outstanding"}}))
        self.assertTrue(fits_question("Doanh thu bán ghi nợ tháng này?", value))

    def test_paraphrase_never_touches_words_the_spec_copies(self):
        from datamate.llm.finetune import paraphrase
        spec = {"operation": "value", "measure": {"metric": "revenue"}, "periods": [{"text": "tháng trước"}]}
        self.assertEqual(paraphrase("Doanh thu tháng trước bao nhiêu?", spec), "Doanh số tháng trước bao nhiêu?")
        self.assertIsNone(paraphrase("Tháng trước bán bao nhiêu?", spec))

    def test_reply_drops_empty_keys_and_reason(self):
        from datamate.llm.finetune import reply
        self.assertEqual(reply({"operation": "value", "filters": [], "reason": "x", "measure": {"metric": "revenue"}}),
                         '{"operation": "value", "measure": {"metric": "revenue"}}')

    def test_training_set_keeps_every_rescue_and_is_repeatable(self):
        from datamate.llm import finetune
        verified = [{"id": f"v{i}"} for i in range(finetune.VERIFIED_KEPT + 50)]
        rescued = [{"id": "r1"}, {"id": "r2"}]
        first = finetune.training_set(verified, rescued)
        self.assertEqual(len(first), finetune.VERIFIED_KEPT + 2)
        self.assertTrue({"r1", "r2"} <= {e["id"] for e in first})
        self.assertEqual(first, finetune.training_set(verified, rescued))


class ToppingTests(unittest.TestCase):
    """A topping written in the drink's cell is its own item (rulebook rule on toppings)."""

    def sales(self, products, amounts, qty=None):
        import pandas as pd
        qty = qty or [1] * len(products)
        return pd.DataFrame({"_order_id": [f"O{i}" for i in range(len(products))], "_product": products,
                             "_qty": qty, "_base_qty": qty, "_amount": amounts,
                             "_price": [a / q for a, q in zip(amounts, qty)], "_unit": ["ly"] * len(products),
                             "_cost": [None] * len(products)})

    def test_drink_plus_topping_becomes_two_items_with_the_topping_price(self):
        from datamate.ingest.toppings import split_toppings
        sales = self.sales(["Topping Trân châu đen", "Trà sữa + Topping Trân châu đen", "Hồng trà (thêm trân châu đen x2)"],
                           [7000, 74000, 44000], qty=[1, 2, 1])
        out = split_toppings(sales)
        rows = list(zip(out["_order_id"], out["_product"], out["_qty"], out["_amount"]))
        self.assertIn(("O1", "Trà sữa", 2, 60000.0), rows)
        self.assertIn(("O1", "Topping Trân châu đen", 2, 14000.0), rows)
        self.assertIn(("O2", "Hồng trà", 1, 30000.0), rows)
        self.assertIn(("O2", "Topping Trân châu đen", 2, 14000.0), rows)
        self.assertEqual(out["_amount"].sum(), sales["_amount"].sum())

    def test_names_that_are_not_drink_and_topping_stay_whole(self):
        from datamate.ingest.toppings import split_toppings
        sales = self.sales(["Combo A + B", "Topping Kem cheese", "Topping Trân châu (đen)", "Trà sữa trân châu"],
                           [50000, 12000, 7000, 35000])
        self.assertIs(split_toppings(sales), sales)


class SourceTests(unittest.TestCase):
    def test_no_control_characters_in_lab_sources(self):
        from pathlib import Path
        for path in (Path(__file__).resolve().parents[1] / "src" / "datamate").rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            self.assertFalse(any(ord(ch) < 32 and ch not in "\n\r\t" for ch in text), path.name)


class SubmissionLineTests(unittest.TestCase):
    def test_every_line_has_an_answer_key(self):
        from datamate.pipeline import submission_line
        self.assertEqual(submission_line({"id": "q1", "type": "unanswerable", "reason": "không ghi"}),
                         {"id": "q1", "type": "unanswerable", "answer": None, "reason": "không ghi"})
        self.assertEqual(submission_line({"id": "q2", "type": "abstain"}), {"id": "q2", "type": "abstain", "answer": None})
        self.assertEqual(submission_line({"id": "q3", "type": "number", "answer": 5}), {"id": "q3", "type": "number", "answer": 5})


if __name__ == "__main__":
    unittest.main()


class IntentTests(unittest.TestCase):
    def test_total_revenue_is_withheld_for_a_product_group_but_not_a_customer_group(self):
        from datamate.solvers.intent import contradiction
        reason = "planner E5. Total Revenue"
        self.assertEqual(contradiction("Tháng 3/2025 nhóm mắt mũi họng bán được bao nhiêu tiền?", "number", reason),
                         "category_vs_total_revenue")
        self.assertIsNone(contradiction("Tháng 3/2025 khách nhóm sỉ mua bao nhiêu tiền?", "number", reason))
        self.assertIsNone(contradiction("Tiệm thu được mấy tiền trong tháng 3/2025?", "number", reason))

    def test_an_amount_threshold_and_a_price_are_read(self):
        from datamate.solvers.intent import contradiction
        count = "planner E0.1c Order / Bill Count"
        self.assertEqual(contradiction("tháng 6/2025 có bao nhiêu đơn có tiền hàng đủ 41.000 đồng lên không?", "number", count),
                         "count_condition")
        self.assertEqual(contradiction("tháng 6/2025 có mấy đơn từ 50k trở lên?", "number", count), "count_condition")
        self.assertIsNone(contradiction("tháng 6/2025 có bao nhiêu đơn hàng?", "number", count))
        item = "planner E3. Specific Product / Category Revenue / Quantity"
        self.assertEqual(contradiction("01/12/2025 shop bán sinh tố bơ M giá bao nhiêu một ly?", "number", item),
                         "price_vs_quantity")
        self.assertIsNone(contradiction("tháng 3/2026 doanh thu trà vải (M) là bao nhiêu?", "number", item))
        self.assertIsNone(contradiction("tháng 3/2026 bán được bao nhiêu ly trà vải (M)?", "number", item))

    def test_weekdays_and_named_customers_are_qualifiers(self):
        from datamate.solvers.intent import unread
        self.assertEqual(unread("Doanh thu các ngày chủ nhật tháng 3/2026?", "planner E5. Total Revenue"), ["chu nhat"])
        self.assertEqual(unread("Tháng 3/2026 khách Trần Văn Bình mua bao nhiêu tiền?", "planner E5. Total Revenue"),
                         ["khach tran van binh"])
        self.assertEqual(unread("Tháng 3/2026 khách Trần Văn Bình mua bao nhiêu tiền?", "Doanh thu của Trần Văn Bình"), [])
        self.assertEqual(unread("Doanh thu 3 thang tu tháng 3/2025 den tháng 5/2025, thang nao cao nhat?",
                                "§1/§2 tháng có doanh thu cao nhất trong chuỗi"), [])  # not "thứ 3"
        self.assertEqual(unread("Doanh thu thứ 3 tháng 5/2025 bao nhiêu?", "planner E5. Total Revenue"), ["thu 3"])

    def test_an_answer_of_the_wrong_kind_is_withheld(self):
        from types import SimpleNamespace
        from datamate.solvers.planner import LabPlanner
        planner = object.__new__(LabPlanner)
        ws = SimpleNamespace(_kind_names={"staff": {"lan"}, "customer": {"binh"}, "product": {"mi hao hao"}, "supplier": set()})
        self.assertTrue(planner._wrong_kind("Ai là nhân viên bán tốt nhất tháng 7?", "Mì Hảo Hảo", ws))
        self.assertFalse(planner._wrong_kind("Ai là nhân viên bán giỏi nhất tháng 7?", "Lan", ws))
        self.assertFalse(planner._wrong_kind("Món nào bán chạy nhất tháng 7?", "Mì Hảo Hảo", ws))

    def test_a_named_item_or_person_is_not_the_whole_shop(self):
        from types import SimpleNamespace
        from datamate.solvers.planner import LabPlanner
        planner = object.__new__(LabPlanner)
        ws = SimpleNamespace(_kind_names={"staff": {"lan"}, "customer": {"tran minh khoa"},
                                          "product": {"coc sac 20w xiaomi", "mi hao hao", "da"}, "supplier": set()})
        self.assertTrue(planner._names_one("Tháng 2/2026 Cốc sạc 20W Xiaomi bán được mấy tiền?", ws))
        self.assertTrue(planner._names_one("Tran Minh Khoa thang 4/26 mua het bnhiu tien?", ws))
        self.assertFalse(planner._names_one("Tháng 2/2026 Lan bán bao nhiêu tiền?", ws))  # one word: maybe not a name
        self.assertFalse(planner._names_one("Tháng 2/2026 quán thu về bao nhiêu tiền?", ws))
        ws = SimpleNamespace(_kind_names={"product": {"cu sac 20w xiaomi", "dau hu chien gion",
                                                      "bao tay so sinh set 5 doi"}})
        self.assertTrue(planner._names_one("Cốc sạc 20W Xiaomi tháng 2 bán mấy tiền?", ws))
        self.assertTrue(planner._names_one("Tháng 10/2025 Đậu phụ rán giòn thu được mấy tiền?", ws))  # northern words
        self.assertTrue(planner._names_one("Găng tay sơ sinh set 5 đôi tháng 1 bán được mấy tiền?", ws))

    def test_expenses_sum_the_ledger_inside_the_period_and_need_a_ledger(self):
        from types import SimpleNamespace
        import pandas as pd
        from datamate.engine.plan_context import Period, PlanError
        from datamate.engine.plan_executor import expenses, not_answerable
        ledger = pd.DataFrame({"ngay_chi": ["2025-01-01", "2025-01-05", "2025-02-01"], "so_tien": [100.0, 50.0, 7.0]})
        ws = SimpleNamespace(tables={"sotay_chiphi": ledger})
        self.assertEqual(expenses(ws, Period("2025-01-01", "2025-01-31")), 150.0)
        with self.assertRaises(PlanError) as error:
            expenses(SimpleNamespace(tables={"sales": ledger}), Period("2025-01-01", "2025-01-31"))
        self.assertIsNotNone(not_answerable(error.exception.reason))

    def test_a_date_answer_outside_the_asked_window_is_withheld(self):
        from datamate.engine_core.temporal import TemporalEngine
        from datamate.solvers.planner import LabPlanner
        from datamate.paths import TRAIN_DIR
        planner = LabPlanner(TemporalEngine(str(TRAIN_DIR / "calendar.csv")))
        question = "doanh thu ngày nào cao nhất tháng 6 2025?"
        self.assertTrue(planner._date_outside(question, "2026-05-25", "2026-06-07"))
        self.assertFalse(planner._date_outside(question, "2026-05-25", "2025-06-07"))
        self.assertFalse(planner._date_outside("lô gần hết hạn nhất tháng 6/2025 có hạn dùng ngày nào", "2026-05-25", "2029-04-20"))

    def test_a_branch_that_read_another_month_is_withheld(self):
        from datamate.engine_core.temporal import TemporalEngine
        from datamate.solvers.planner import LabPlanner
        from datamate.paths import TRAIN_DIR
        planner = LabPlanner(TemporalEngine(str(TRAIN_DIR / "calendar.csv")))
        question = "tháng 6/2025 mặt hàng nào cho lời nhiều nhất?"
        self.assertTrue(planner._read_another_month(question, "2026-08-08", "Mặt hàng lãi gộp cao nhất 2026-08"))
        self.assertFalse(planner._read_another_month(question, "2026-08-08", "Mặt hàng lãi gộp cao nhất 2025-06"))
        self.assertFalse(planner._read_another_month(question, "2026-08-08", "§3 bán chạy nhất"))

    def test_a_named_window_the_planner_read_as_all_data_is_withheld(self):
        from datamate.engine_core.temporal import TemporalEngine
        from datamate.solvers.planner import LabPlanner
        from datamate.paths import TRAIN_DIR
        planner = LabPlanner(TemporalEngine(str(TRAIN_DIR / "calendar.csv")))
        self.assertTrue(planner._open_period("doanh thu tuan trc cua cua hang la bao nhiêu", "2026-04-30"))
        # a phrase the engine now reads without marks is no longer open
        self.assertFalse(planner._open_period("doanh thu tuan trước cua cua hang la bao nhiêu", "2026-04-30"))
        self.assertFalse(planner._open_period("Doanh thu tuần trước là bao nhiêu?", "2026-04-30"))
        self.assertFalse(planner._open_period("Đến hết ngày 15/04/2026 có bao nhiêu khách còn nợ?", "2026-04-30"))

    def test_a_name_off_by_a_letter_is_still_the_name_p0_read(self):
        from types import SimpleNamespace
        from datamate.pipeline import unmatched_name
        def trace(value, reason, field="category"):
            return SimpleNamespace(llm_status=f"rulebook:{field}_unresolved", p0_reason=reason,
                                   llm={"raw": {"filters": [{"column": field, "value": value}]}})
        self.assertFalse(unmatched_name(trace("căm sóc cá nhân", "§1/§3 mặt hàng doanh thu cao nhất nhóm chăm sóc cá nhân")))
        self.assertFalse(unmatched_name(trace("gia vị", "§1/§3 mặt hàng doanh thu cao nhất nhóm gia vị")))
        self.assertTrue(unmatched_name(trace("đồ uống", "§1/§3 mặt hàng doanh thu cao nhất nhóm gia vị")))
        self.assertTrue(unmatched_name(trace("Xiaomi Redmi Note 14", "Doanh thu Xiaomi Redmi Note 15", "product")))
        self.assertTrue(unmatched_name(trace("mì tôm", "Doanh thu mít tôm", "product")))  # short words must match
        nothing_named = SimpleNamespace(llm_status="period_unresolved", p0_reason="Nhóm tuổi nợ đến hết ngày 2025-07-06",
                                        llm={"raw": {"filters": [{"column": "customer_key", "value": "khách còn nợ"}]}})
        self.assertFalse(unmatched_name(nothing_named))  # a period the parser lost names nothing P0 skipped

    def test_counts_with_conditions_the_order_count_does_not_read(self):
        from datamate.solvers.intent import contradiction
        self.assertEqual(contradiction("Có mấy đơn ghi nợ với hạn trả sau hôm nay?", "number",
                                       "planner E0.1c Order / Bill Count"), "count_condition")
        self.assertEqual(contradiction("tháng 5/2025 số đơn có tiền hàng từ 650.000đ trở lên", "number",
                                       "§1/§2 số lượng đơn hàng"), "count_condition")
        self.assertIsNone(contradiction("tháng 5/2025 có bao nhiêu đơn", "number", "§1/§2 số lượng đơn hàng"))
        self.assertEqual(contradiction("Tính tới hết 06/09/2026 có bao nhiêu người còn thiếu tiền?", "number",
                                       "Tổng số nợ khách còn thiếu đến hết ngày 2026-09-06"), "count_vs_amount")
        self.assertIsNone(contradiction("Tính tới hết 06/09/2026 có mấy khách đang nợ?", "number", "§4 số khách nợ"))
        self.assertEqual(contradiction("tháng 5 bao nhiêu khách có ít nhất 7 đơn?", "number",
                                       "planner E0.1h Orders with Revenue >= Threshold"), "customers_vs_order_threshold")
        self.assertIsNone(contradiction("tháng 5 có mấy đơn doanh thu từ 900.000 đồng trở lên?", "number",
                                        "planner E0.1h Orders with Revenue >= Threshold"))

    def test_averages_and_per_channel_values_are_not_the_total(self):
        from datamate.solvers.intent import contradiction
        self.assertEqual(contradiction("tuần rồi trung bình một đơn mang về mấy tiền?", "number",
                                       "planner E5. Total Revenue"), "average_vs_total_revenue")
        self.assertEqual(contradiction("tháng 5/2026 đơn trên sàn với đơn qua Zalo OA, từng bên doanh thu bao nhiêu", "number",
                                       "planner E5. Total Revenue"), "per_part_vs_total_revenue")
        self.assertEqual(contradiction("doanh thu đơn Zalo OA và đơn điện thoại, mỗi kênh bao nhiêu?", "number",
                                       "planner E5. Total Revenue"), "per_part_vs_total_revenue")
        self.assertIsNone(contradiction("doanh thu tháng 5/2026 bao nhiêu?", "number", "planner E5. Total Revenue"))

    def test_deliveries_and_counts_are_not_sales_or_rankings(self):
        from datamate.solvers.intent import contradiction
        self.assertEqual(contradiction("Đơn đặt trong tháng 3/2026, đến nay đã giao được mấy thùng Sơn Dulux 5L?", "number",
                                       "§1/§2 số lượng sản phẩm Sơn Dulux 5L"), "delivered_vs_sold")
        self.assertIsNone(contradiction("Tháng 3/2026 bán được bao nhiêu thùng Sơn Dulux 5L?", "number",
                                        "§1/§2 số lượng sản phẩm Sơn Dulux 5L"))
        self.assertEqual(contradiction("Tháng 5/26 có mấy khách mới làm thẻ thành viên?", "list", "planner D1. Customer Ranking"),
                         "count_vs_ranking")
        self.assertIsNone(contradiction("Top 3 khách nào mua nhiều nhất tháng 5?", "list", "planner D1. Customer Ranking"))

    def test_an_llm_answer_of_the_wrong_shape_gives_way(self):
        from types import SimpleNamespace
        from datamate.pipeline import p0_fits_the_shape
        trace = SimpleNamespace(normalized="khách nào tháng 5/2026 đặt nhiều đơn nhất?")
        self.assertTrue(p0_fits_the_shape(trace, {"type": "string", "answer": "An"}, {"type": "list", "answer": ["An", "Bình"]}))
        trace = SimpleNamespace(normalized="top 3 khách nào mua nhiều đơn nhất tháng 5?")
        self.assertFalse(p0_fits_the_shape(trace, {"type": "string", "answer": "An"}, {"type": "list", "answer": ["An", "Bình"]}))
        trace = SimpleNamespace(normalized="trong các tháng 2/2026, 3/2026, 4/2026 tháng nào bán nhiều tiền nhất?")
        self.assertTrue(p0_fits_the_shape(trace, {"type": "date", "answer": "2026-03"}, {"type": "date", "answer": "2026-02-28"}))

    def test_p0_answers_that_answer_another_question_are_withheld(self):
        from datamate.solvers.intent import contradiction
        self.assertEqual(contradiction("tính doanh thu các đơn trả bằng chuyển khoản tháng 5/2025", "number",
                                       "planner E# cancelled orders count"), "order_status")
        self.assertIsNone(contradiction("tháng 5/2025 có bao nhiêu đơn bị huỷ", "number", "planner E# cancelled orders count"))
        self.assertEqual(contradiction("doanh thu Zalo OA và tại quầy tháng này lần lượt là bao nhiêu?", "number",
                                       "planner E# total revenue"), "two_values")
        self.assertIsNone(contradiction("doanh thu Zalo OA và tại quầy tháng này lần lượt là bao nhiêu?", "list",
                                        "planner E# total revenue"))
        self.assertEqual(contradiction("Tháng 3/2025, số nhập trừ số bán của Telfast là bao nhiêu viên?", "number",
                                       "planner E3. Specific Product / Category Revenue / Quantity"), "stock_change")
        self.assertIsNone(contradiction("Tháng 3/2025 bán được bao nhiêu viên Telfast?", "number",
                                        "planner E3. Specific Product / Category Revenue / Quantity"))


class LotCountSpecTests(unittest.TestCase):
    def test_lots_and_items_can_be_counted_without_having(self):
        from datamate.llm.query_spec import parse_spec
        tables = {"order_lines": ["order_id", "order_date", "product", "amount"]}
        raw = {"answer_type": "number", "operation": "count_groups", "source": "order_lines",
               "measure": {"metric": "expiring_stock_value"}, "group_by": "lot",
               "params": {"expiry_between": "từ 15/01/2026 đến hết ngày 30/04/2026"}}
        spec, errors = parse_spec(raw, tables)
        self.assertEqual(errors, [])
        self.assertEqual(spec.group_by, "lot")
        _, errors = parse_spec({**raw, "measure": {"metric": "revenue"}}, tables)
        self.assertTrue(any("group_by" in e for e in errors))


class HeldOutTrustTests(unittest.TestCase):
    def test_a_signature_counts_only_on_shops_it_was_not_learned_from(self):
        from datamate.guard.router import held_out_counts
        items = [("a", "one shop", True)] * 9                                  # never seen elsewhere
        items += [(shop, "every shop", True) for shop in "abc" for _ in range(5)]
        items += [("a", "half", True)] * 6 + [("b", "half", False)] * 2        # right only where learned
        table, unknown = held_out_counts(items)
        self.assertNotIn("one shop", table)
        self.assertEqual(table["every shop"], [15, 15])
        self.assertEqual(table["half"], [2, 0])        # b's answers, judged by what a taught
        self.assertEqual(unknown, [9 + 6, 9 + 6])      # a's answers: b alone gave too few

    def test_trust_table_prior_is_the_precision_of_unknown_signatures(self):
        records = [{"business_id": shop, "prediction": {"type": "number", "answer": 1},
                    "reason": reason, "status": status}
                   for shop, reason, status in [("a", "total revenue", "correct")] * 5
                   + [("b", "total revenue", "correct")] * 5 + [("b", "bia tiger sold", "incorrect")] * 6]
        trust = TrustTable.learn(records)
        self.assertEqual(trust.precision(signature("total revenue", "number")), 1.0)
        self.assertIsNone(trust.precision(signature("bia tiger sold", "number")))
        self.assertEqual(trust.prior, 0.0)

    def test_llm_trust_is_held_out_by_shop_too(self):
        from datamate.guard.llm_trust import LLMTrust
        def row(shop, status, right):
            return {"business_id": shop, "llm": {}, "llm_status": status,
                    "llm_prediction": {"type": "number", "answer": 1}, "truth": {"type": "number", "answer": 1 if right else 2}}
        rows = [row("a", "dpc:value:revenue", True)] * 6 + [row("b", "dpc:value:revenue", False)] * 6
        trust = LLMTrust.learn(rows)
        self.assertEqual(trust.table["dpc:value:revenue"], [12, 6])
        self.assertFalse(trust.passes("dpc:value:revenue"))


class CrossCheckTests(unittest.TestCase):
    def setUp(self):  # the learned confidence is tested on its own (test_a_doubtful_p0_answer_is_checked)
        import datamate.pipeline as pipeline_module
        self._confidence, pipeline_module.CONFIDENCE = pipeline_module.CONFIDENCE, None

    def tearDown(self):
        import datamate.pipeline as pipeline_module
        pipeline_module.CONFIDENCE = self._confidence

    def _pipeline(self, llm_answer):
        from types import SimpleNamespace
        from datamate.pipeline import Pipeline
        pipeline = object.__new__(Pipeline)
        pipeline.policy = "router"
        pipeline._llm = lambda question, normalized, ws, trace: llm_answer
        pipeline.llm_trust = SimpleNamespace(passes=lambda status: True)
        pipeline.arbiter = SimpleNamespace(prefers_p0=lambda p0, llm, reason: False)
        pipeline._fallback_ok = lambda p0, reason: True
        return pipeline

    SHIFT = "Doanh thu ca chiều tháng 3/2026 là bao nhiêu?"

    def _run(self, llm_answer, question=SHIFT, spec=None):
        from types import SimpleNamespace
        p0 = {"id": "q", "type": "number", "answer": 100}
        trace = SimpleNamespace(normalized=question, llm_status="dpc:value:revenue", p0_reason="planner E5. Total Revenue",
                                llm={"raw": spec or {"operation": "value"}}, extra={})
        return self._pipeline(llm_answer)._trusted_p0({"id": "q"}, p0, None, trace)

    def test_p0_answers_alone_when_its_solver_read_the_whole_question(self):
        from datamate.solvers.intent import unread
        self.assertEqual(unread(self.SHIFT, "planner E5. Total Revenue"), ["ca chieu"])
        self.assertEqual(unread(self.SHIFT, "doanh thu ca chiều"), [])
        llm_never_called = None  # _llm would return None and fail if called
        self.assertEqual(self._run(llm_never_called, question="Doanh thu tháng 3/2026 là bao nhiêu?")[1], "p0")

    def test_a_named_item_the_whole_shop_answer_dropped(self):
        import pandas as pd
        from types import SimpleNamespace
        from datamate.solvers.intent import named_item
        ws = SimpleNamespace(tables={"sales": pd.DataFrame({
            "_product": ["Sơn Maxilite trong nhà 18L", "Máy bơm nước Panasonic GP-129JXK 125W", "Trứng gà so", "Trà vải (L)"],
            "_category": ["Sơn", "Điện nước", "Thực phẩm", "Trà"]})})
        total = "planner E5. Total Revenue"
        self.assertEqual(named_item("tien ban son maxilite o nha 18L tháng 9/2025 la bao nhieu di?", total, ws),
                         "Sơn Maxilite trong nhà 18L")
        self.assertEqual(named_item("doanh thu may bong nuoc panasonic gp-129jxk 125w tháng 12/2025?", total, ws),
                         "Máy bơm nước Panasonic GP-129JXK 125W")
        self.assertIsNone(named_item("doanh thu tháng 9/2025 la bao nhieu?", total, ws))
        self.assertIsNone(named_item("so don bi huy trong tháng 7 năm 2026 la bao nhieu", "§1/§2 số lượng đơn hủy", ws))  # "so"
        # a branch that reads the item: the name is its own business
        self.assertIsNone(named_item("tra vai (l) doi gia tu 45.000d len 47.000d", "§5 số lượng đơn vị cơ bản 30 ngày", ws))
        self.assertIsNone(named_item("tien ban son maxilite o nha 18L tháng 9/2025", total, None))

    def test_a_whole_shop_answer_to_an_item_question_is_no_answer(self):
        import pandas as pd
        from types import SimpleNamespace
        ws = SimpleNamespace(tables={"sales": pd.DataFrame({"_product": ["Sơn Maxilite trong nhà 18L"]})})
        question = "tien ban son maxilite o nha 18L tháng 9/2025 la bao nhieu di?"
        p0 = {"id": "q", "type": "number", "answer": 1627106800}
        trace = SimpleNamespace(normalized=question, llm_status="", p0_reason="planner E5. Total Revenue", llm=None, extra={})
        final, branch = self._pipeline({"id": "q", "type": "abstain"})._trusted_p0({"id": "q"}, p0, ws, trace)
        self.assertEqual((final["type"], branch), ("abstain", "p0_item_unread"))
        self.assertEqual(trace.extra["unread"], ["item Sơn Maxilite trong nhà 18L"])
        agreed = self._pipeline(dict(p0))._trusted_p0({"id": "q"}, p0, ws, trace)
        self.assertEqual(agreed[1], "p0_agreed")

    def test_an_unread_word_or_a_rewrite_over_p0_is_checked(self):
        from types import SimpleNamespace
        p0 = {"id": "q", "type": "number", "answer": 17}
        for reason, unread_words, why in (
                ("§1/§2 số lượng sản phẩm Trà xanh 0 độ 455ml", ["tôngf"], "word tôngf"),
                ("planner E4. Order Count [canonicalized over §1/§2 số lượng đơn hàng]", [], "rewrite over P0")):
            trace = SimpleNamespace(normalized="giùm tôngf kho trà xanh 0 độ 455ml cuoi ngay hom nay", llm_status="",
                                    p0_reason=reason, llm=None, extra={"unread_words": unread_words})
            final, branch = self._pipeline({"id": "q", "type": "number", "answer": 102})._trusted_p0({"id": "q"}, p0, None, trace)
            self.assertIn(why, trace.extra["unread"])
            self.assertNotEqual(branch, "p0")
        clean = SimpleNamespace(normalized="tồn kho trà xanh 0 độ 455ml cuối ngày hôm nay", llm_status="",
                                p0_reason="§1/§2 tồn kho Trà xanh 0 độ 455ml", llm=None, extra={"unread_words": []})
        self.assertEqual(self._pipeline(None)._trusted_p0({"id": "q"}, p0, None, clean)[1], "p0")

    def test_a_doubtful_p0_answer_is_checked(self):
        from types import SimpleNamespace
        import datamate.pipeline as pipeline_module
        from datamate.guard.p0_confidence import Confidence
        from datamate.guard.router import Route, TrustTable
        question = "Doanh thu trung bình mỗi đơn tháng 3/2026 là bao nhiêu?"
        p0 = {"id": "q", "type": "number", "answer": 100}
        pipeline_module.CONFIDENCE = Confidence(["novel"], [0.0], [1.0], [-3.0], 3.0, 0.85)
        for words, doubted in (({"doanh", "thu", "thang", "la", "bao", "nhieu", "trung", "binh", "moi", "don"}, False),
                               ({"doanh", "thu", "thang", "la", "bao", "nhieu"}, True)):
            pipeline = self._pipeline({"id": "q", "type": "number", "answer": 100})
            pipeline.trust = TrustTable({}, 0.9)
            trace = SimpleNamespace(normalized=question, llm_status="", p0_reason="planner E5. Total Revenue", llm=None,
                                    route=Route("p0", "trusted", 0.99), time=None,
                                    extra={"unread_words": [], "read_changes": []})
            with mock.patch.object(pipeline_module, "signature_words", lambda: {"number:planner e# total revenue": words}):
                branch = pipeline._trusted_p0({"id": "q", "question": question}, p0, None, trace)[1]
            self.assertEqual(branch, "p0_agreed" if doubted else "p0")
            self.assertEqual(any(m.startswith("confidence") for m in trace.extra.get("unread", [])), doubted)

    def test_a_likely_wrong_p0_answer_without_a_second_voice_is_withheld(self):
        from types import SimpleNamespace
        import datamate.pipeline as pipeline_module
        from datamate.guard.p0_confidence import Confidence
        from datamate.guard.router import Route, TrustTable
        question = "Doanh thu trung bình mỗi đơn tháng 3/2026 là bao nhiêu?"
        p0 = {"id": "q", "type": "number", "answer": 100}
        pipeline_module.CONFIDENCE = Confidence(["novel"], [0.0], [1.0], [-3.0], 3.0, 0.85)  # p = 0.14 here
        pipeline = self._pipeline({"id": "q", "type": "abstain", "answer": None})
        pipeline.trust = TrustTable({}, 0.9)
        trace = SimpleNamespace(normalized=question, llm_status="", p0_reason="planner E5. Total Revenue", llm=None,
                                route=Route("p0", "trusted", 0.99), time=None, extra={"unread_words": [], "read_changes": []})
        with mock.patch.object(pipeline_module, "signature_words",
                               lambda: {"number:planner e# total revenue": {"doanh", "thu", "thang", "la", "bao", "nhieu"}}):
            final, branch = pipeline._trusted_p0({"id": "q", "question": question}, p0, None, trace)
        self.assertEqual((final["type"], branch), ("abstain", "p0_doubted"))

    def test_a_checked_p0_answer_stands_when_the_llm_agrees_or_has_none(self):
        self.assertEqual(self._run({"id": "q", "type": "number", "answer": 100}), (
            {"id": "q", "type": "number", "answer": 100}, "p0_agreed"))
        self.assertEqual(self._run({"id": "q", "type": "abstain"})[1], "p0")
        # the parser calling the shop's recorded value unanswerable has missed it, no more
        self.assertEqual(self._run({"id": "q", "type": "unanswerable", "answer": None}), (
            {"id": "q", "type": "number", "answer": 100}, "p0"))

    def test_the_llm_wins_a_disagreement_when_its_spec_reads_the_qualifier(self):
        spec = {"operation": "value", "filters": [{"column": "shift", "value": "chiều"}]}
        final, branch = self._run({"id": "q", "type": "number", "answer": 7}, spec=spec)
        self.assertEqual((final["answer"], branch), (7, "llm_over_p0"))

    def test_a_disagreement_without_evidence_is_an_abstain(self):
        final, branch = self._run({"id": "q", "type": "number", "answer": 7})
        self.assertEqual((final["type"], branch), ("abstain", "disputed"))

    def test_an_amount_for_a_which_question_falls_back_to_p0s_name(self):
        from types import SimpleNamespace
        p0 = {"id": "q", "type": "string", "answer": "Cty Hà Sơn"}
        trace = SimpleNamespace(normalized="tháng 6/2025 quán mình nhập hàng của nhà cung cấp nào nhiều tiền nhất",
                                p0_reason="§2 nhà cung cấp nhập nhiều", llm_status="dpc:value:purchase", extra={})
        final, branch = self._pipeline(None)._judge({"id": "q"}, p0, {"id": "q", "type": "number", "answer": 0}, trace)
        self.assertEqual((final["answer"], branch), ("Cty Hà Sơn", "p0_fallback"))
        from datamate.pipeline import asks_a_name
        self.assertFalse(asks_a_name("nhà cung cấp nào nhập bao nhiêu tiền"))

    def test_p0_wins_when_the_llm_drops_a_qualifier_p0_read(self):
        from types import SimpleNamespace
        p0 = {"id": "q", "type": "string", "answer": "Dầu gội Clear 630g"}
        llm = {"id": "q", "type": "string", "answer": "Bột giặt OMO 3kg"}
        question = "Trong nhóm chăm sóc cá nhân, tháng 11/2025 món nào bán được nhiều tiền nhất?"
        trace = lambda spec: SimpleNamespace(normalized=question, llm={"raw": spec}, llm_status="dpc:argmax:revenue",
                                             p0_reason="§1/§3 mặt hàng doanh thu cao nhất nhóm chăm sóc cá nhân", extra={})
        unfiltered = {"operation": "argmax", "group_by": "product"}
        final, branch = self._pipeline(None)._judge({"id": "q"}, p0, llm, trace(unfiltered))
        self.assertEqual((final["answer"], branch), ("Dầu gội Clear 630g", "p0_reads_more"))
        filtered = {**unfiltered, "filters": [{"column": "category", "value": "chăm sóc cá nhân"}]}
        self.assertEqual(self._pipeline(None)._judge({"id": "q"}, p0, llm, trace(filtered))[1], "llm")


class ParallelTests(unittest.TestCase):
    def _pipeline(self, backend):
        import threading
        import time
        from types import SimpleNamespace
        from datamate.llm.local_model import LocalModel
        model = LocalModel("fake", "qwen")
        model.active_backend = backend
        state = {"inside": 0, "most_inside": 0, "waiting": 0, "most_waiting": 0}
        guard = threading.Lock()

        def server(messages):
            with guard:
                state["waiting"] += 1
                state["most_waiting"] = max(state["most_waiting"], state["waiting"])
            time.sleep(0.05)
            with guard:
                state["waiting"] -= 1
            return "{}", 1, 1, 0.05

        def answer(question):
            with guard:
                state["inside"] += 1
                state["most_inside"] = max(state["most_inside"], state["inside"])
            time.sleep(0.005)  # P0 work
            with guard:
                state["inside"] -= 1
            if question["id"] == "bad":
                raise ValueError("broken question")
            model.generate([{"role": "user", "content": question["id"]}])
            return {"id": question["id"]}, None

        model._generate_vllm_api = server
        model._generate_hf = lambda messages, stop_on_json=True: server(messages)
        return SimpleNamespace(parser=SimpleNamespace(model=model), answer=answer), state

    def test_vllm_questions_wait_on_the_server_together_but_run_p0_one_at_a_time(self):
        from datamate.pipeline import answer_all
        pipeline, state = self._pipeline("vllm_api")
        questions = [{"id": f"q{i}"} for i in range(12)] + [{"id": "bad"}]
        results = list(answer_all(pipeline, questions, workers=6))
        self.assertEqual([r[0]["id"] for r in results[:-1]], [q["id"] for q in questions[:-1]])
        self.assertIsInstance(results[-1], ValueError)
        self.assertEqual(state["most_inside"], 1)
        self.assertGreater(state["most_waiting"], 1)
        self.assertIsNone(pipeline.parser.model.outside)

    def test_other_backends_answer_one_by_one(self):
        from datamate.pipeline import answer_all
        pipeline, state = self._pipeline("hf")
        results = list(answer_all(pipeline, [{"id": f"q{i}"} for i in range(4)], workers=6))
        self.assertEqual(len(results), 4)
        self.assertEqual(state["most_waiting"], 1)


class EmptyListTests(unittest.TestCase):
    def test_an_empty_list_is_never_submitted(self):
        prediction, verdict = check({"id": "q", "type": "list", "answer": []}, "liệt kê các món", None)
        self.assertEqual((prediction["type"], verdict), ("abstain", "empty list"))


class TypeCompatibleTests(unittest.TestCase):
    def test_a_list_fits_a_number_question_only_when_several_numbers_are_asked(self):
        from datamate.pipeline import is_type_compatible
        self.assertTrue(is_type_compatible("list", "number", "tháng 4 doanh thu tại quầy và online mỗi bên bao nhiêu"))
        self.assertFalse(is_type_compatible("list", "number", "doanh thu tháng 4 so với tháng 3 tăng bao nhiêu vậy"))
        self.assertFalse(is_type_compatible("list", "number", "Tháng 4, cửa hàng bán được bao nhiêu đơn?"))

    def test_a_table_needs_a_whole_word(self):
        from datamate.pipeline import is_type_compatible
        self.assertFalse(is_type_compatible("table", "number", "trà nóng bán được bao nhiêu ly"))
        self.assertTrue(is_type_compatible("table", "number", "top 3 khách còn nợ nhiều nhất"))


class ConsensusTests(unittest.TestCase):
    """The five-layer judge: a lone answer and a "no data" claim."""

    def _judge(self, p0, llm, question="tháng 5/2025 bán được bao nhiêu đơn", guess="number",
               reason="§7 dữ liệu không có"):
        from types import SimpleNamespace
        from unittest import mock
        trace = SimpleNamespace(normalized=question, llm={"raw": {"operation": "value"}}, llm_status="dpc:value:orders",
                                p0_reason=reason, extra={})
        with mock.patch("datamate.pipeline.detect_expected_type", return_value=guess):
            return CrossCheckTests._pipeline(self, None)._judge({"id": "q"}, p0, llm, trace)

    def test_the_type_guess_never_vetoes_a_lone_answer(self):
        none = {"id": "q", "type": "abstain", "answer": None}
        final, branch = self._judge(none, {"id": "q", "type": "number", "answer": 12}, guess="list")
        self.assertEqual((final["answer"], branch), (12, "llm"))

    def test_a_value_from_the_shops_columns_beats_a_no_data_claim(self):
        unanswerable = {"id": "q", "type": "unanswerable", "answer": None}
        final, branch = self._judge(unanswerable, {"id": "q", "type": "number", "answer": 12})
        self.assertEqual((final["answer"], branch), (12, "llm_over_p0_unanswerable"))
        final, branch = self._judge(unanswerable, {"id": "q", "type": "abstain", "answer": None})
        self.assertEqual((final["type"], branch), ("unanswerable", "p0_unanswerable"))


class IntentLLMTests(unittest.TestCase):
    """A P0 answer the intent view doubts is kept only when the parser reads the same value."""

    def _run(self, llm_answer, asked_before=None, status_record=(10, 6)):
        from types import SimpleNamespace
        from unittest import mock
        from datamate import pipeline as pl
        from datamate.guard.llm_trust import LLMTrust
        pipeline = object.__new__(pl.Pipeline)
        pipeline.policy, pipeline.parser = "router", object()
        pipeline.llm_trust = LLMTrust({"dpc:value:order_count": list(status_record)})
        calls = []

        def ask(question, normalized, ws, trace):
            calls.append(1)
            trace.llm_status = "dpc:value:order_count"
            return llm_answer
        pipeline._llm = ask
        trace = pl.Trace(normalized="so don hang quy 1", p0_reason="§1/§2 số lượng đơn hàng",
                         final_branch="p0", llm=asked_before)
        doubt = SimpleNamespace(disagrees=lambda q, reason, shop=None: "intent_view: asked like 'x'")
        p0 = {"id": "q", "type": "number", "answer": 120}
        with mock.patch.object(pl, "get_intent_view", return_value=doubt):
            final = pipeline._intent({"id": "q", "question": "so don hang quy 1"}, p0, trace, ws=object())
        return final, trace.final_branch, len(calls)

    def test_the_same_value_from_the_parser_keeps_p0(self):
        final, branch, calls = self._run({"id": "q", "type": "number", "answer": 120})
        self.assertEqual((final["answer"], branch, calls), (120, "intent_llm_agreed", 1))

    def test_another_value_or_none_withholds(self):
        for llm in ({"id": "q", "type": "number", "answer": 37}, {"id": "q", "type": "abstain"}):
            final, branch, _ = self._run(llm)
            self.assertEqual((final["type"], branch), ("abstain", "intent_view"))

    def test_a_trusted_parser_value_replaces_the_doubted_answer(self):
        final, branch, _ = self._run({"id": "q", "type": "number", "answer": 37}, status_record=(10, 9))
        self.assertEqual((final["answer"], branch), (37, "intent_llm_over_p0"))

    def test_a_parser_already_asked_is_not_asked_again(self):
        final, branch, calls = self._run({"id": "q", "type": "number", "answer": 120}, asked_before={"raw": {}})
        self.assertEqual((final["type"], branch, calls), ("abstain", "intent_view", 0))


class UnboundedFlowTests(unittest.TestCase):
    """A sales total or order count P0 gave over no period is doubted like the intent view's doubts."""

    def _trace(self, reason, start):
        from datamate import pipeline as pl
        return pl.Trace(p0_reason=reason, time=pl.TimeScope(start, start, False), final_branch="p0")

    def test_a_flow_over_no_period_is_doubted(self):
        from datamate.pipeline import unbounded_flow
        for reason in ("planner E5. Total Revenue [canonicalized]", "planner E0.1c Order / Bill Count",
                       "planner E4. Order Count", "§1/§2 số lượng đơn hàng [canonicalized]"):
            self.assertIsNotNone(unbounded_flow(self._trace(reason, None)), reason)

    def test_a_period_read_or_a_state_or_a_narrower_count_is_not(self):
        from datamate.pipeline import unbounded_flow
        self.assertIsNone(unbounded_flow(self._trace("planner E5. Total Revenue", "2026-08-01")))
        for reason in ("Tổng số nợ khách còn thiếu đến hết ngày 2026-08-14", "§1/§2 số lượng sản phẩm Bia Tiger",
                       "§1/§2 số lượng đơn hàng ca chiều",
                       "§1/§2 số lượng đơn hủy [canonicalized over planner E0.1c Order / Bill Count]"):
            self.assertIsNone(unbounded_flow(self._trace(reason, None)), reason)


class OneNameTests(unittest.TestCase):
    """A list of one name for a question asking one name is that name; a list asked stays a list."""

    def _shape(self, question, answer):
        from datamate import pipeline as pl
        return pl.one_name(question, {"id": "q", "type": "list", "answer": answer}, pl.Trace())

    def test_one_name_asked(self):
        for question in ("tuần rồi ai mua hàng nhiều tiền nhất?", "nhân viên nào có doanh thu cao nhất tháng 2/2026"):
            self.assertEqual(self._shape(question, ["NV003"]), {"id": "q", "type": "string", "answer": "NV003"})

    def test_a_list_asked_or_several_values_stay(self):
        for question in ("top 1 món bán chạy nhất tháng này là món nào", "liệt kê khách nào mua nhiều nhất",
                         "3 mặt hàng nào bán chạy nhất", "những khách nào mua nhiều nhất"):
            self.assertEqual(self._shape(question, ["A"])["type"], "list", question)
        self.assertEqual(self._shape("ai mua nhiều nhất", ["A", "B"])["type"], "list")
        self.assertEqual(self._shape("doanh thu tháng nào cao nhất", [120])["type"], "list")

