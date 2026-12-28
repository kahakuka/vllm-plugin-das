"""Validate the five long runs and export nearest-rank percentiles."""
import csv
import json
import math
from pathlib import Path
from statistics import mean

def export(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

root = Path('runs/k3_tile8')
summary = []
for c in (40, 42, 44, 46, 48):
    path = root / f'c{c}x10'
    s = json.loads((path / 'summary.json').read_text())
    rows = json.loads((path / 'bench.json').read_text())['rows']
    assert len(rows) == s['completed'] == c*10 and s['failed'] == 0
    assert len(set(r['index'] for r in rows)) == len(rows)
    for r in rows:
        assert (r['prompt_tokens'], r['completion_tokens']) == (122112, 1078)
        r['tpot_ms'] = r['generation_ms'] / (r['completion_tokens'] - 1)
        r['e2e_ms'] = r['ttft_ms'] + r['generation_ms']
    assert math.isclose(mean(r['tpot_ms'] for r in rows), s['mean_tpot_ms'])
    assert math.isclose(len(rows)/s['duration_s'], s['rps'])
    assert math.isclose(s['rps'] * 1078 * 60 / s['cards'], s['tpm'])
    export(path/'requests.csv', sorted(rows, key=lambda r:r['index']))
    d = {k:s[k] for k in ('concurrency','completed','failed','duration_s','cards','rps','tpm','mean_tpot_ms','server_tpot_ms','mean_ttft_ms','accept_length','preemptions')}
    d['output_tokens_per_s'] = s['rps'] * 1078
    d['requests_tpot_lt25'] = sum(r['tpot_ms'] < 25 for r in rows)
    d['mean_e2e_ms'] = mean(r['e2e_ms'] for r in rows)
    for k in ('tpot_ms','ttft_ms','e2e_ms'):
        values = sorted(r[k] for r in rows)
        for p in (50,90,95,99,100):
            d[f'p{p}_{k}'] = values[math.ceil(len(values)*p/100)-1]
    summary.append(d)
export(root/'long_metrics.csv',summary)
