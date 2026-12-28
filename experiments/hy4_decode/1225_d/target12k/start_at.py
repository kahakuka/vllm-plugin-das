"""One controller per experiment. No device queries or launches before START."""
from datetime import datetime
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
import json
from lease import ROOT, START, MARK, check, cleanup

os.chdir(ROOT)
lock = open('controller.lock','a+')
fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
lock.seek(0)
lock.truncate()
print(os.getpid(),file=lock,flush=True)
print('Scheduled for',datetime.fromtimestamp(START).astimezone(),flush=True)
while time.time() < START:
    if Path('STOP').exists():
        sys.exit()
    time.sleep(min(30, max(0,START-time.time())))
check()
print('Active', datetime.now().astimezone(),flush=True)
env = {**os.environ, MARK:str(ROOT), 'HCU_ADAPTER_HOST':'none', 'VLLM_PLUGINS':'none',
       'HIP_VISIBLE_DEVICES':'-1', 'NO_PROXY':'*'}
with open('logs/tune.log','a') as log:
    try:
        while not Path('STOP').exists():
            plan = json.loads(Path('plan.json').read_text())
            if not any(not (Path('runs')/trial['name']/'done').exists() for trial in plan):
                print('Queue finished, no active service. Waiting for updated plan.',flush=True)
                while not Path('STOP').exists() and plan == json.loads(Path('plan.json').read_text()):
                    time.sleep(15)
                continue
            proc = subprocess.Popen([sys.executable,'-u','tune.py'],env=env,stdout=log,stderr=subprocess.STDOUT)
            while proc.poll() is None and not Path('STOP').exists():
                time.sleep(3)
            if proc.poll() not in (None,0) and not Path('STOP').exists():
                raise RuntimeError('See logs/tune.log for exit '+str(proc.returncode))
    finally:
        cleanup()

