import random
import unittest

import duckdb

from datamate.engine_core.ingestion import SALES_IN_ORDER


class SalesOrderTests(unittest.TestCase):
    """A sales table joined in DuckDB comes out in one order whatever order the join produced."""

    ROWS = [("ORD2", "2025-01-02", "Trà", 1.0), ("ORD1", "2025-01-02", "Cà phê", 2.0),
            ("ORD1", "2025-01-02", "Bạc xỉu", 1.0), ("ORD3", "2025-01-01", "Trà", 3.0),
            ("ORD3", "2025-01-01", "Trà", 1.0)]

    def _ordered(self, rows):
        conn = duckdb.connect()
        conn.execute("CREATE TABLE sales (_order_id VARCHAR, _order_date VARCHAR, _product VARCHAR, _qty DOUBLE)")
        conn.executemany("INSERT INTO sales VALUES (?, ?, ?, ?)", rows)
        return conn.execute(SALES_IN_ORDER).fetchall()

    def test_any_insertion_order_gives_the_same_table(self):
        expected = self._ordered(self.ROWS)
        for seed in range(5):
            shuffled = self.ROWS[:]
            random.Random(seed).shuffle(shuffled)
            self.assertEqual(self._ordered(shuffled), expected)

    def test_by_date_then_order_then_line(self):
        self.assertEqual([(r[1], r[0]) for r in self._ordered(self.ROWS)][:3],
                         [("2025-01-01", "ORD3"), ("2025-01-01", "ORD3"), ("2025-01-02", "ORD1")])


if __name__ == "__main__":
    unittest.main()
