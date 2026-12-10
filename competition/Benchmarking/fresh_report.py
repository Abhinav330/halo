"""Base vs Charlie on one Dataset B split, 3 seeds each: the rows of the submission's results table.

Task score and valid rate come from each run's summary.json (with --recount_summary). The raw-reply rows rescore the
model's own reply (raw_output) with the unchanged Examiner, and status accuracy counts the raw reply's statuses that
match gold, with no validity check and no recount (as Benchmarking/status_accuracy.py). No calls.
Run from competition/:  python Benchmarking/fresh_report.py [fresh|test]   (default fresh)
"""
import json, statistics, sys
from pathlib import Path

sys.path.insert(0, 'Examiner')
import examiner as ex  # noqa: E402

split = sys.argv[1] if len(sys.argv) > 1 else 'fresh'
RUNS = {'base': f'base-{split}', 'charlie': 'sft-v5c-checkpoint-300' + ('' if split == 'test' else f'-{split}')}
cases = {c['case_id']: c for c in ex.read_jsonl(Path('Datasets/Dataset_B/data') / f'{split}.jsonl')}


def status_hits(case, raw):
    m = ex.FENCE.match(raw)
    try:
        found = {x['requirement_id']: x.get('status') for x in json.loads(m.group(1) if m else raw)['findings']}
    except Exception:
        found = {}
    return sum(found.get(i) == case['gold'][i] for i in case['ids']), len(case['ids'])


rows = {}
for side, prefix in RUNS.items():
    per = []
    for seed in range(3):
        d = Path('Benchmarking') / f'{prefix}-t0.3-low-s{seed}'
        code = json.load(open(d / 'summary.json', encoding='utf-8'))['code']
        raw_scores, raw_valid, right, total = [], [], 0, 0
        for r in ex.read_jsonl(d / 'outputs.jsonl'):
            c, raw = cases[r['case_id']], r.get('raw_output', r['output'])
            s = ex.score(c, raw)
            raw_scores.append(s['score']); raw_valid.append(s['valid'])
            h, t = status_hits(c, raw); right += h; total += t
        per.append({'task score': code['score'], 'valid rate': code['valid_rate'],
                    'false assurance': code['false_assurance'],
                    'task score, raw': statistics.mean(raw_scores), 'valid rate, raw': statistics.mean(raw_valid),
                    'status accuracy, raw': right / total, 'reports': code['reports']})
    rows[side] = per

print(f'split {split}: {len(cases)} cases')
for k in rows['base'][0]:
    b = [p[k] for p in rows['base']]; c = [p[k] for p in rows['charlie']]
    print(f'{k:22} base {statistics.mean(b):.3f} {[round(x, 3) for x in b]}   charlie {statistics.mean(c):.3f} {[round(x, 3) for x in c]}')
