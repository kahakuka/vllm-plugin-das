"""Host interval since previous target DP sync, grouped by that step."""
import csv
from collections import defaultdict
from itertools import pairwise
from statistics import mean, median
import sys


def group(rows):
    groups = defaultdict(list)
    for prev, cur in pairwise(rows):
        assert len(prev) == len(cur) == 27
        ms = (int(cur[0]) - int(prev[0])) / 1e6
        tokens = list(map(int, prev[3:11]))
        uniform = set(map(int, prev[11:19]))
        requests = list(map(int, prev[19:27]))
        category = 'mixed'
        if ms > 1000 or not max(tokens):
            category = 'gap'
        elif uniform == {4}:
            category = 'full' if min(requests) == max(requests) == 11 else 'partial'
        groups[category, prev[1], int(prev[2])].append(ms)
    return groups


if __name__ == '__main__':
    for file in sys.argv[1:]:
        with open(file) as f:
            data = group(csv.reader(f))
        print(file, 'category mode padded_tokens n mean_ms median_ms sum_s')
        for key, times in sorted(data.items()):
            print(*key, len(times), '%.3f %.3f %.2f' % (mean(times), median(times), sum(times)/1000))
