"""Bound the lifetime of the tuning jobs to the reserved machine window."""
import os
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
END = datetime.fromisoformat("2026-12-29T08:00:00+08:00").timestamp()
MARK = 'HY4_D_1225_ROOT'
import json

def owned():
    session = None if not (ROOT / "run_d.json").exists() else json.loads((ROOT / 'run_d.json').read_text())['pgid']
    for path in Path('/proc').glob('[0-9]*'):
        try:
            pid = int(path.name)
            if pid == os.getpid():
                continue
            env = (path / 'environ').read_bytes().split(b'\0')
            if (f'{MARK}={ROOT}'.encode() in env or
                    (os.getsid(pid) == session and (path / 'cwd').resolve() == ROOT)):
                yield pid
        except (OSError, ProcessLookupError):
            pass

def check():
    if time.time() >= END or (ROOT / 'STOP').exists():
        raise SystemExit("D tuning lease closed")

def cleanup():
    import subprocess
    (ROOT / 'STOP').touch()
    for step in range(60):
        pids = list(owned())
        print(datetime.now().astimezone(), 'owned', pids)
        if not pids:
            break
        if step == 0 or step >= 15:
            for pid in pids:
                try:
                    os.kill(pid, signal.SIGTERM if step == 0 else signal.SIGKILL)
                except ProcessLookupError:
                    pass
        time.sleep(2)
    time.sleep(4)
    subprocess.run(['rocm-smi', '--showmeminfo', 'vram'])

if __name__ == '__main__':
    if sys.argv[1] == 'guard':
        print('Guard active', datetime.now().astimezone(), 'stop at', datetime.fromtimestamp(END).astimezone())
        while time.time() < END and not (ROOT / 'STOP').exists():
            time.sleep(min(10, max(0, END - time.time())))
        cleanup()
    elif sys.argv[1] == 'check':
        check()
    else:
        print(list(owned()))
