import json
import os
from pathlib import Path
import signal
import sys

base = Path(__file__).resolve().parent
for role in sys.argv[1:]:
    record = json.loads((base / f'run_{role}.json').read_text())
    pid = record['pid']
    stat = Path(f'/proc/{pid}/stat')
    if not stat.exists():
        print(f'{role}: parent already exited; inspect remaining group {pid}')
        continue
    ticks = stat.read_text().rsplit(') ', 1)[1].split()[19]
    if (ticks != record['start_ticks'] or os.getpgid(pid) != record['pgid']
            or os.readlink('/proc/self/ns/pid') != record['pid_namespace']):
        raise SystemExit(f'{role}: process identity mismatch')
    os.killpg(record['pgid'], signal.SIGTERM)
    print(f'{role}: sent SIGTERM to owned group {pid}')
