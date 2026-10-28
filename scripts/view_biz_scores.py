import json

with open('result/deep_audit_v7/summary.json', encoding='utf-8') as f:
    s = json.load(f)

by_biz = s['by_business']
sorted_biz = sorted(by_biz.items(), key=lambda kv: kv[1]['PA'])

print('=== 10 WORST BUSINESSES ===')
for b, stats in sorted_biz[:10]:
    print(f"{b}: PA={stats['PA']:+.4f} (corr={stats['correct']}, inc={stats['incorrect']}, abs={stats['abstain']}, total={stats['total']})")

print('\n=== 10 BEST BUSINESSES ===')
for b, stats in sorted_biz[-10:]:
    print(f"{b}: PA={stats['PA']:+.4f} (corr={stats['correct']}, inc={stats['incorrect']}, abs={stats['abstain']}, total={stats['total']})")
