"""The intent view: kinds of answer from P0's reasons, kinds learned to be the same, the gate."""

import unittest

from datamate.guard.intent_view import IntentView, reason_class, shared_words

try:
    import torch
except ImportError:  # the view needs torch; so do these tests
    torch = None


class TestKinds(unittest.TestCase):
    def test_numbers_and_one_shops_names_are_dropped(self):
        shared = shared_words({"a": ["§1/§2 số lượng sản phẩm Nếp cái hoa vàng"],
                               "b": ["§1/§2 số lượng sản phẩm Bia Tiger"],
                               "c": ["§1/§2 số lượng sản phẩm Sữa đặc"]})
        self.assertEqual(reason_class("§1/§2 số lượng sản phẩm Bia Tiger [canonicalized]", shared),
                         "§ # § # so luong san pham")


@unittest.skipIf(torch is None, "torch not installed")
class TestGate(unittest.TestCase):
    def view(self, classes, shops, vectors, k=3, floor=0.8):
        view = IntentView.__new__(IntentView)
        view.torch = torch
        view.shared = frozenset("planner e # total revenue gia tri trung binh mot don hang so luong".split())
        view.classes, view.shops = classes, shops
        view.vectors = torch.nn.functional.normalize(torch.tensor(vectors, dtype=torch.float), dim=-1)
        view.known = frozenset(classes) - {"other"}
        view.calibrate(k, floor)
        return view

    def test_a_kind_no_neighbour_has_is_withheld_one_they_share_is_not(self):
        avg, total = "gia tri trung binh mot don hang", "planner e # total revenue"
        view = self.view([avg, avg, avg, total, total], ["a", "b", "c", "d", "e"],
                         [[1, 0], [1, 0.05], [1, 0.1], [0, 1], [0.05, 1]])
        near_avg = [(0.99, avg), (0.98, avg), (0.97, avg)]
        view.neighbours = lambda q, shop=None: near_avg
        self.assertIsNotNone(view.disagrees("q", "planner E5. Total Revenue"))  # asked like an average
        self.assertIsNone(view.disagrees("q", "giá trị trung bình một đơn hàng"))
        far = [(0.5, avg), (0.4, avg), (0.3, avg)]
        view.neighbours = lambda q, shop=None: far
        self.assertIsNone(view.disagrees("q", "planner E5. Total Revenue"))  # neighbours too far to say

    def test_kinds_that_are_neighbours_in_clean_questions_are_one(self):
        # two shops answer one question through two branches: their clean questions sit together
        one, two = "planner e # total revenue", "so luong don hang"
        view = self.view([one, two, one, two], ["a", "b", "c", "d"], [[1, 0], [1, 0.01], [1, 0.02], [1, 0.03]], k=3)
        self.assertTrue(view.same_kind(one, two))
        view.neighbours = lambda q, shop=None: [(0.99, two), (0.98, two), (0.97, two)]
        self.assertIsNone(view.disagrees("q", "planner E5. Total Revenue"))


if __name__ == "__main__":
    unittest.main()
