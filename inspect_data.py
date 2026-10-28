import os
import sys
import json
import sqlite3
import pandas as pd
from collections import Counter

sys.stdout.reconfigure(encoding='utf-8')

def analyze():
    print("==================================================================")
    print("                     DATAMATE DATASET ANALYSIS                     ")
    print("==================================================================")
    
    # 1. Overview of Archives
    print("\n--- 1. ARCHIVE & DIRECTORY STRUCTURE ---")
    for set_name in ['train', 'public_test']:
        data_dir = os.path.join(set_name, 'data')
        biz_list = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])
        
        with open(os.path.join(set_name, 'questions.jsonl'), 'r', encoding='utf-8') as f:
            qs = [json.loads(line) for line in f]
            
        print(f"[{set_name.upper()}]:")
        print(f"  - Businesses: {len(biz_list)} ({biz_list[0]} .. {biz_list[-1]})")
        print(f"  - Questions: {len(qs)}")
        if os.path.exists(os.path.join(set_name, 'answers.jsonl')):
            with open(os.path.join(set_name, 'answers.jsonl'), 'r', encoding='utf-8') as f:
                ans = [json.loads(line) for line in f]
            print(f"  - Answers: {len(ans)}")
        else:
            print(f"  - Answers: None (Hidden evaluation test set)")

    # 2. dev_006 SQLite inspection
    print("\n--- 2. dev_006 SQLITE SCHEMA ---")
    conn = sqlite3.connect('public_test/data/dev_006/pos.sqlite')
    c = conn.cursor()
    c.execute("SELECT name FROM sqlite_master WHERE type='table'")
    tables = [r[0] for r in c.fetchall()]
    print("Tables:", tables)
    for t in tables:
        c.execute(f"PRAGMA table_info('{t}')")
        cols = [f"{r[1]} ({r[2]})" for r in c.fetchall()]
        c.execute(f"SELECT COUNT(*) FROM '{t}'")
        cnt = c.fetchone()[0]
        print(f"  Table '{t}' ({cnt:,} rows):")
        print("    ", ", ".join(cols[:8]))
        if len(cols) > 8:
            print("    ", ", ".join(cols[8:]))
    conn.close()

    # 3. Biz 123 SQLite inspection in train
    print("\n--- 3. biz_123 SQLITE SCHEMA (in train) ---")
    conn = sqlite3.connect('train/data/biz_123/pos.sqlite')
    c = conn.cursor()
    c.execute("SELECT name FROM sqlite_master WHERE type='table'")
    tables = [r[0] for r in c.fetchall()]
    print("Tables:", tables)
    for t in tables:
        c.execute(f"PRAGMA table_info('{t}')")
        cols = [f"{r[1]} ({r[2]})" for r in c.fetchall()]
        c.execute(f"SELECT COUNT(*) FROM '{t}'")
        cnt = c.fetchone()[0]
        print(f"  Table '{t}' ({cnt:,} rows):")
        print("    ", ", ".join(cols[:8]))
        if len(cols) > 8:
            print("    ", ", ".join(cols[8:]))
    conn.close()

if __name__ == '__main__':
    analyze()
