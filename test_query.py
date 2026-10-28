import sys
sys.stdout.reconfigure(encoding='utf-8')
from app.ingestion import get_workspace, _WORKSPACE_CACHE

_WORKSPACE_CACHE.clear()
ws = get_workspace('biz_102')

# Question 1: q_06fad07d2128: "Hôm qua cửa hàng bán được mấy đơn?" (as_of: 2026-03-29) -> yesterday: 2026-03-28
sql1 = "SELECT COUNT(DISTINCT _order_id) FROM sales WHERE _order_date = '2026-03-28' AND _is_valid_order = true"
ans1 = ws.duckdb_conn.execute(sql1).fetchone()[0]
print("Question 1 (Orders on 2026-03-28):", ans1, "Expected: 73 ->", "PASS" if ans1 == 73 else "FAIL")

# Question 2: q_0e8470f64962: "tháng 4/2026 bans Bột ngọt Ajinomoto 400g được bao nhiêu tieenf" -> Expected: 6075000
sql2 = """
SELECT SUM(_amount) 
FROM sales 
WHERE _order_date >= '2026-04-01' AND _order_date <= '2026-04-30' 
  AND _is_valid_order = true 
  AND LOWER(_product) LIKE '%bột ngọt ajinomoto 400g%'
"""
ans2 = ws.duckdb_conn.execute(sql2).fetchone()[0]
print("Question 2 (Revenue of Bột ngọt in April 2026):", ans2, "Expected: 6075000 ->", "PASS" if ans2 == 6075000 else "FAIL")

# Question 4: q_122c8d717bba: "revenue hnay la bao nhiu" (as_of: 2026-04-21) -> Expected: 11111900
sql4 = "SELECT SUM(_amount) FROM sales WHERE _order_date = '2026-04-21' AND _is_valid_order = true"
ans4 = ws.duckdb_conn.execute(sql4).fetchone()[0]
print("Question 4 (Revenue on 2026-04-21):", ans4, "Expected: 11111900 ->", "PASS" if ans4 == 11111900 else "FAIL")

# Question 5: q_124574891ffd: "Tính riêng ngày hôm nay, cửa hàng bán đc bao nhiêu đơn hàng" (as_of: 2025-10-30) -> Expected: 59
sql5 = "SELECT COUNT(DISTINCT _order_id) FROM sales WHERE _order_date = '2025-10-30' AND _is_valid_order = true"
ans5 = ws.duckdb_conn.execute(sql5).fetchone()[0]
print("Question 5 (Orders on 2025-10-30):", ans5, "Expected: 59 ->", "PASS" if ans5 == 59 else "FAIL")

# Question 3: q_112c84a433a5: "Doanh thu tháng 5/2026 tăng hay giảm bao nhiêu phần trăm so với tháng trước?" -> Expected: -1.79
rev_may = ws.duckdb_conn.execute("SELECT SUM(_amount) FROM sales WHERE _order_date >= '2026-05-01' AND _order_date <= '2026-05-31' AND _is_valid_order = true").fetchone()[0]
rev_apr = ws.duckdb_conn.execute("SELECT SUM(_amount) FROM sales WHERE _order_date >= '2026-04-01' AND _order_date <= '2026-04-30' AND _is_valid_order = true").fetchone()[0]
growth = round((rev_may - rev_apr) / rev_apr * 100, 2)
print("Question 3 (Growth May 2026 vs Apr 2026):", growth, "Expected: -1.79 ->", "PASS" if growth == -1.79 else "FAIL")
