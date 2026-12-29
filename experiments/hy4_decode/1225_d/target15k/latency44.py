"""Explain client TPOT changes with the server's per-output-event histograms."""
from pathlib import Path
from statistics import mean
import json
import re
import sys
from metrics import counts


def inspect(root):
    data = json.loads((root / 'bench.json').read_text())
    n = data['completed']
    assert n == len(data['rows']) and not data['failed']
    before, after = [root / f'bench_{phase}.prom' for phase in ('before', 'after')]
    d = counts(after)
    d.subtract(counts(before))

    def buckets(file):
        bins = {100: 0, 150: 0, 200: 0}
        for line in file.read_text().splitlines():
            if line.startswith('vllm:inter_token_latency_seconds_bucket{'):
                ms = float(re.search('le="([^"]+)"', line)[1]) * 1000
                if ms in bins:
                    bins[ms] += float(line.split('}')[1])
        return bins

    pre, post = buckets(before), buckets(after)
    num = d['inter_token_latency_seconds_count']
    assert num == 270 * n
    assert d['request_decode_time_seconds_count'] == n
    itl = 1000 * d['inter_token_latency_seconds_sum'] / num
    decode = 1000 * d['request_decode_time_seconds_sum'] / n
    client = mean(r['generation_ms'] for r in data['rows'])
    assert abs(itl * 270 - decode) < 1e-4
    assert abs(client / 1077 - data['mean_tpot_ms']) < 1e-6
    print(root, 'n', n, 'stream chunks/request', round(mean(r['stream_chunks'] for r in data['rows']), 2))
    print('  client mean TPOT %.5f ms, generation %.1f ms, server decode %.1f ms' %
          (client / 1077, client, decode))
    print('  server interval %.3f ms, %% above each ms threshold' % itl,
          {k:round(100 * (1 - (post[k] - pre[k]) / num), 3) for k in pre})
    print('  client TTFT %.1f ms, server queue %.1f ms, prefill %.1f ms' % (
        data['mean_ttft_ms'], 1000 * d['request_queue_time_seconds_sum'] / n,
        1000 * d['request_prefill_time_seconds_sum'] / n))


if __name__ == '__main__':
    for path in sys.argv[1:]:
        inspect(Path(path))

