"""ingest/column_model.py: the column-role model fills what the rules left empty, behind a data check."""

import os
import unittest
from unittest import mock

import pandas as pd

from datamate.ingest import column_model
from datamate.ingest.attributes import fill


def _sales(**columns) -> pd.DataFrame:
    base = {"_order_id": ["O1", "O1", "O2", "O3"], "_order_date": ["2026-01-01"] * 4,
            "_amount": [10.0, 20.0, 30.0, 40.0], "_product": ["A", "B", "A", "B"],
            "_channel": [""] * 4, "_payment_method": [""] * 4, "_customer_group": [""] * 4,
            "_seller": [""] * 4, "_category": [""] * 4}
    base.update(columns)
    return pd.DataFrame(base)


class ColumnModelTests(unittest.TestCase):
    def fill_with(self, answers, sales):
        def role(column):
            return answers.get(column["header"])
        with mock.patch.dict(os.environ, {"DATAMATE_COLUMN_LLM_URL": "http://test"}), \
                mock.patch.object(column_model, "_role", side_effect=role):
            return fill(sales, {"sales": sales})

    def test_an_unnamed_column_the_model_names_fills_the_attribute(self):
        sales = _sales(cot_9=["Khách tới", None, "Gọi đặt", "Khách tới"])
        out = self.fill_with({"cot 9": "channel"}, sales)
        self.assertEqual(out["_channel"].tolist(), ["Khách tới", "Khách tới", "Gọi đặt", "Khách tới"])

    def test_a_channel_holding_the_customers_names_is_refused(self):
        sales = _sales(cot_9=["Lan", "Lan", "Hùng", "Mai"], khach=["Lan", "Lan", "Hùng", "Mai"])
        out = self.fill_with({"cot 9": "channel"}, sales)
        self.assertTrue((out["_channel"] == "").all())

    def test_money_is_never_shown_as_a_label_column(self):
        sales = _sales(cot_9=["10.000đ", "25k", "30.000", "5"])
        out = self.fill_with({"cot 9": "payment_method"}, sales)
        self.assertTrue((out["_payment_method"] == "").all())

    def test_product_list_group_among_undescribed_columns(self):
        catalog = pd.DataFrame({"ten_hang": ["Bia", "Coca", "Bánh", "Kẹo"], "phan_nhom": ["đồ uống", "đồ uống", "bánh kẹo", "bánh kẹo"],
                                "ghi_chu": ["Bia", "Coca", "Bánh", "Kẹo"]})
        answers = {"phan nhom": "category", "ghi chu": "category"}
        with mock.patch.dict(os.environ, {"DATAMATE_COLUMN_LLM_URL": "http://test"}), \
                mock.patch.object(column_model, "_role", side_effect=lambda c: answers.get(c["header"])):
            found = column_model.model_columns(catalog, {"category": "category"}, "DanhMuc",
                                               lambda s: s.nunique() >= 2, ["phan_nhom", "ghi_chu"])
        self.assertEqual(found, {"category": "phan_nhom"})  # "ghi_chu" repeats the item names

    def test_the_readme_words_the_rules_did_not_read_reach_the_model(self):
        from types import SimpleNamespace
        sales = _sales(cot_9=["Khách tới", None, "Gọi đặt", "Khách tới"])
        readme = SimpleNamespace(sections=[SimpleNamespace(columns={"cot_9": "Khách biết tới quán qua đâu"})])
        seen = []
        with mock.patch.dict(os.environ, {"DATAMATE_COLUMN_LLM_URL": "http://test"}), \
                mock.patch.object(column_model, "_role", side_effect=lambda c: seen.append(c) or "channel"):
            out = fill(sales, {"sales": sales}, readme)
        self.assertEqual(seen[0]["description"], "Khách biết tới quán qua đâu")
        self.assertEqual(out["_channel"].iloc[2], "Gọi đặt")

    def test_staff_codes_in_an_order_list_are_joined_on_the_order_id(self):
        sales = _sales()
        orders = pd.DataFrame({"ma_don": ["O1", "O2", "O3"], "khach": ["Lan", "Hùng", "Mai"],
                               "nguoi_phu_trach": ["nv001", "nv002", "nv001"]})
        answers = {"nguoi phu trach": "staff"}
        with mock.patch.dict(os.environ, {"DATAMATE_COLUMN_LLM_URL": "http://test"}), \
                mock.patch.object(column_model, "_role", side_effect=lambda c: answers.get(c["header"])):
            out = fill(sales, {"sales": sales, "DanhSachHoaDon": orders})
        self.assertEqual(out["_seller"].tolist(), ["nv001", "nv001", "nv002", "nv001"])

    def test_an_order_list_column_the_model_does_not_name_stays_unused(self):
        sales = _sales()
        orders = pd.DataFrame({"ma_don": ["O1", "O2", "O3"], "cot_2": ["nv001", "nv002", "nv001"]})
        with mock.patch.dict(os.environ, {"DATAMATE_COLUMN_LLM_URL": "http://test"}), \
                mock.patch.object(column_model, "_role", return_value=None):
            out = fill(sales, {"sales": sales, "DanhSachHoaDon": orders})
        self.assertTrue((out["_seller"] == "").all())

    def test_off_without_a_server(self):
        sales = _sales(cot_9=["Khách tới", "Khách tới", "Gọi đặt", "Khách tới"])
        with mock.patch.dict(os.environ, {"DATAMATE_COLUMN_LLM_URL": ""}), \
                mock.patch.object(column_model, "_role") as role:
            out = fill(sales, {"sales": sales})
        role.assert_not_called()
        self.assertTrue((out["_channel"] == "").all())


if __name__ == "__main__":
    unittest.main()
