"""Unit tests for TemplateRouter."""

from __future__ import annotations

import unittest
from demo_lab.router.template_router import TemplateRouter, get_template_router


class TestTemplateRouter(unittest.TestCase):
    def test_singleton(self):
        r1 = get_template_router()
        r2 = get_template_router()
        self.assertIs(r1, r2)

    def test_route_known_query(self):
        router = get_template_router()
        matches = router.route("Doanh thu tháng 5/2026 của mặt hàng Trà vải (M)", top_k=1)
        self.assertTrue(len(matches) > 0)
        score, cand = matches[0]
        self.assertGreater(score, 0.2)
        self.assertIn("Trà vải (M)", cand["raw"])

    def test_empty_query(self):
        router = get_template_router()
        self.assertEqual(router.route(""), [])
        self.assertIsNone(router.canonicalize(""))


if __name__ == "__main__":
    unittest.main()
