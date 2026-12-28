"""Check the split between local prefix hits and the DecodeBench transfer."""
from pathlib import Path
import sys
from metrics import counts
from report import read

print("label tier n mean_ms p95_ms card_tpm local_hits/request connector_hits/request")
for arg in sys.argv[1:]:
    path = Path(arg)
    row = read(path / 'summary.json')
    n = row[3]
    d = counts(path / 'bench_after.prom')
    d.subtract(counts(path / 'bench_before.prom'))
    local = d['prefix_cache_hits_total']
    external = d['external_prefix_cache_hits_total']
    assert d['prompt_tokens_total'] == d['prefix_cache_queries_total'] == 122112 * n
    assert local + d['external_prefix_cache_queries_total'] == 122112 * n
    assert local + external == 122111 * n
    assert d['generation_tokens_total'] == 1078 * n
    print(row[13], row[14], n, *(f'{v:.5f}' for v in
          (row[6], row[7], row[10], local/n, external/n)))
