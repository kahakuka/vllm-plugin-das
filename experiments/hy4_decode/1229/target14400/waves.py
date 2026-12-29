"""Compare client timing by request index group. The client refills continuously."""
from pathlib import Path
import json
from statistics import mean
import sys

from report import read

for arg in sys.argv[1:]:
    path = Path(arg)
    summary = read(path/'summary.json')
    rows = sorted(json.loads((path/'bench.json').read_text())['rows'], key=lambda r:r['index'])
    c = summary[1]
    assert all(i == row['index'] for i,row in enumerate(rows))
    print(path, 'mean TPOT', summary[6], 'output TPM/card', summary[10])
    print('requests  mean TTFT ms  mean TPOT ms   P95 TPOT ms')
    for start in range(0, len(rows), c):
        group = rows[start:start+c]
        times = sorted(r['generation_ms']/1077 for r in group)
        ttft = mean(r['ttft_ms'] for r in group)
        p95 = times[(95*c-1)//100]
        print(f'{start+1:3}-{start+c:3} {ttft:14.2f} {mean(times):13.5f} {p95:13.5f}')

