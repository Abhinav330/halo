"""Per-requirement status accuracy on the raw replies, with no validity check and no --recount_summary.

Reads each run's outputs.jsonl, takes `raw_output` (the model's own reply, before any recount), parses its findings and
counts how many requirement statuses match gold. A reply that does not parse scores 0 on all its requirements.
Run from competition/:  python Benchmarking/status_accuracy.py
"""
import glob
import json
import sys

sys.path.insert(0, 'Examiner')
import examiner as ex  # noqa: E402

RUNS = {'base': 'base-test', 'charlie': 'sft-v5c-checkpoint-300'}

cases = {}
for line in open('Datasets/Dataset_B/data/test.jsonl', encoding='utf-8'):
    c = json.loads(line)
    cases[c['case_id']] = c

for name, prefix in RUNS.items():
    accs = []
    for d in sorted(glob.glob(f'Benchmarking/{prefix}-t0.3-low-s[012]')):
        right = total = 0
        for line in open(d + '/outputs.jsonl', encoding='utf-8'):
            if not line.strip():
                continue
            r = json.loads(line)
            raw = r.get('raw_output', r['output'])
            m = ex.FENCE.match(raw)
            try:
                found = {x['requirement_id']: x.get('status') for x in json.loads(m.group(1) if m else raw)['findings']}
            except Exception:
                found = {}
            c = cases[r['case_id']]
            for i in c['ids']:
                total += 1
                right += found.get(i) == c['gold'][i]
        accs.append(right / total)
    print(f'{name}: per seed {[round(a, 3) for a in accs]}, mean {round(sum(accs) / len(accs), 3)}')
