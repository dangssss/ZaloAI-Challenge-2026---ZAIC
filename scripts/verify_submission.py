import json
from collections import Counter

with open("result/submission.jsonl", "r", encoding="utf-8") as f:
    lines = [json.loads(line) for line in f]

print(f"Total submission lines: {len(lines)}")

types = Counter(line["type"] for line in lines)
print("\nType distribution in submission.jsonl:")
for t, count in types.most_common():
    print(f"  {t:<15}: {count:4d} ({count/len(lines)*100:5.1f}%)")

print("\nSample 5 answers:")
for item in lines[:5]:
        print(" ", json.dumps(item, ensure_ascii=True))

# Check logs
import os
log_count = len(os.listdir("result/logs"))
print(f"\nTotal audit log files in result/logs: {log_count}")
