"""Router trust table, rulebook retrieval, spec repair and the answer guard."""

import unittest

from demo_lab.guard.answer_guard import check
from demo_lab.llm.query_parser import extract_json, repair_spec
from demo_lab.guard.router import TrustTable, route, signature
from demo_lab.llm.rulebook import parse_rulebook, relevant_rules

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
        records = [_record("staff revenue", "number", "correct")] * 9 + [_record("staff revenue", "number", "incorrect")]
        records += [_record("customer rank", "string", "incorrect")] * 5 + [_record("customer rank", "string", "correct")] * 5
        trust = TrustTable.learn(records)
        p0 = {"type": "number", "answer": 5}
        self.assertEqual(route(p0, "staff revenue", trust, None, True).branch, "p0")
        self.assertEqual(route({"type": "string", "answer": "A"}, "customer rank", trust, None, True).branch, "llm")
        self.assertEqual(route(p0, "staff revenue", trust, "outside data", True).branch, "unsupported")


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
        from demo_lab.ingest.shop_profile import ShopProfile, _profile_table
        raw = pd.DataFrame({name: ["x"] for name in descriptions})
        info, typed = _profile_table("raw_khach", "khach.xlsx", raw, descriptions, documented=True)
        return ShopProfile("demo", "2026-01-01", "2026-03-31", {info.name: info}, {info.name: typed}, {}, True)

    def test_information_the_shop_does_not_record(self):
        from demo_lab.guard.schema_guard import missing_information
        plain = self._profile({"ten_kh": "tên khách", "sdt": "số điện thoại"})
        self.assertEqual(missing_information("Tháng 3 khách nữ mua bao nhiêu tiền?", plain), "giới tính khách")
        self.assertEqual(missing_information("Có mấy khách ở đường Lê Lợi?", plain), "địa chỉ khách")
        self.assertIsNone(missing_information("Tháng 3 doanh thu bao nhiêu?", plain))

    def test_recorded_information_is_left_to_the_solvers(self):
        from demo_lab.guard.schema_guard import missing_information
        full = self._profile({"ten_kh": "tên khách", "gt": "giới tính", "dc": "địa chỉ"})
        self.assertIsNone(missing_information("Tháng 3 khách nữ mua bao nhiêu tiền?", full))
        self.assertIsNone(missing_information("Có mấy khách ở đường Lê Lợi?", full))


class SourceTests(unittest.TestCase):
    def test_no_control_characters_in_lab_sources(self):
        from pathlib import Path
        for path in Path(__file__).resolve().parents[1].rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            self.assertFalse(any(ord(ch) < 32 and ch not in "\n\r\t" for ch in text), path.name)


if __name__ == "__main__":
    unittest.main()
