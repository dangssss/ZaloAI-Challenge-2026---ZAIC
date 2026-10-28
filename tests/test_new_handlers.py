from app.ingestion import get_workspace
ws = get_workspace('biz_103')

# 1. Customer loyalty percent (July 2025 >= 3 orders)
date_filter = "_order_date >= '2025-07-01' AND _order_date <= '2025-07-31'"
valid_sub = ws.duckdb_conn.execute(f"""
    SELECT _customer, COUNT(DISTINCT _order_id) as cnt
    FROM sales
    WHERE {date_filter} AND _is_valid_order = true
      AND LOWER(_customer) NOT IN ('khách lẻ', 'khach le', 'lẻ', 'le', 'kl', 'vãng lai', '')
    GROUP BY _customer
""").fetchall()
pct = round(sum(1 for c, cnt in valid_sub if cnt >= 3) / len(valid_sub) * 100, 2)
print('1. Customer loyalty pct:', pct, 'GT: 58.77')

# 2. Days with >= 5,500,000 (May 2026)
date_filter = "_order_date >= '2026-05-01' AND _order_date <= '2026-05-31'"
day_cnt = ws.duckdb_conn.execute(f"""
    SELECT COUNT(*) FROM (
        SELECT _order_date, SUM(_amount) as d_rev
        FROM sales
        WHERE {date_filter} AND _is_valid_order = true
        GROUP BY _order_date
        HAVING SUM(_amount) >= 5500000
    )
""").fetchone()[0]
print('2. Days with >= 5.5M:', day_cnt, 'GT: 14')

# 3. Orders with >= 170,000 (Dec 2025)
date_filter = "_order_date >= '2025-12-01' AND _order_date <= '2025-12-31'"
ord_cnt = ws.duckdb_conn.execute(f"""
    SELECT COUNT(*) FROM (
        SELECT _order_id, SUM(_amount) as o_rev
        FROM sales
        WHERE {date_filter} AND _is_valid_order = true
        GROUP BY _order_id
        HAVING SUM(_amount) >= 170000
    )
""").fetchone()[0]
print('3. Orders with >= 170k:', ord_cnt, 'GT: 283')
