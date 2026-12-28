"""Run D-only trials sequentially. Read plan.json again after each variant."""
import json
import os
import signal
import subprocess
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from lease import check, END, owned
from wait_free import wait_free

def say(*msg):
    print(datetime.now(), *msg, flush=True)

def alive(pid):
    stat = Path(f'/proc/{pid}/stat')
    return stat.exists() and stat.read_text().rsplit(') ', 1)[1][0] != 'Z'

def current():
    return json.loads(Path('run_d.json').read_text())

def wait_ready(record):
    for _ in range(300):
        check()
        if not alive(record['pid']):
            raise RuntimeError('service exited')
        try:
            with urllib.request.urlopen('http://127.0.0.1:29330/health',timeout=2) as resp:
                if resp.status == 200:
                    return
        except OSError:
            pass
        time.sleep(3)
    raise TimeoutError('D startup exceeded 15 min')

def stop(record):
    if current()!=record:
        raise SystemExit('record changed; leaving newer service alone')
    subprocess.run(['python3','stop.py','d'],check=True)
    for i in range(45):
        left=[]
        for pid in owned():
            try:
                if os.getsid(pid)==record['pgid']:
                    left.append(pid)
                    if i>=25:
                        os.kill(pid,signal.SIGKILL)
            except ProcessLookupError:
                pass
        if not left:
            return
        time.sleep(2)
    raise SystemExit(f'D workers not released: {left}')

def start(trial):
    wait_free()
    check()
    width=trial['k']+1
    seq=trial['seq']
    batch=trial.get('batch',seq*width)
    assert batch>=width
    sizes=sorted({1,2,4,*range(width,batch+1,width)})
    graph=dict(mode=0,cudagraph_mode='FULL_AND_PIECEWISE',cudagraph_capture_sizes=sizes)
    env=dict(D_K=str(trial['k']),D_MAX_SEQS=str(seq),D_MAX_BATCHED_TOKENS=str(batch),
             D_COMPILATION_CONFIG=json.dumps(graph,separators=(',',':')), **trial.get('env',{}))
    dest=Path('runs')/trial['name']
    dest.mkdir(exist_ok=True)
    (dest/'env.json').write_text(json.dumps(env,indent=2))
    (dest/'serve_d_126.sh').write_bytes(Path('serve_d_126.sh').read_bytes())
    subprocess.run(['python3','launch_126.py','d'],env={**os.environ,**env},check=True)
    record=current()
    (dest/'service.json').write_text(json.dumps(record,indent=2))
    return record

def measure(label, tiers):
    check()
    say('measuring',label,tiers)
    with open(f'logs/{label}.log','xb') as log:
        subprocess.run(['python3','-u','sweep.py',label,*tiers],stdout=log,stderr=subprocess.STDOUT,check=True)

def results():
    if not Path('results.jsonl').exists():
        return []
    return list(map(json.loads,Path('results.jsonl').read_text().splitlines()))

def confirm(name):
    passing=[r for r in results() if r['label']==name and r['pass']]
    if not passing:
        return
    for r in sorted(passing,key=lambda r:-r['tpm']):
        tier=('slot' if r['fixed_slots'] else '')+str(r['concurrency'])+'x10'
        repeats=[]
        for i in (1,2):
            if time.time()>END-480:
                return
            label=f'{name}_confirm{tier}_{i}'
            measure(label,[tier])
            row=results()[-1]
            if not row['pass']:
                break
            repeats.append(row)
        if len(repeats)==2 and all(abs(a-b)/min(a,b)<=.01 for a,b in
            ((repeats[0][key],repeats[1][key]) for key in ['tpm','mean_tpot_ms'])):
            Path('confirmed.json').write_text(json.dumps(repeats,indent=2))
            say('repeated strict pass',name,tier)
            Path('STOP').touch()
            return

def main():
    while time.time()<END-420:
        check()
        trials=json.loads(Path('plan.json').read_text())
        trial=next((t for t in trials if not (Path('runs')/t['name']/'done').exists()),None)
        if not trial:
            say('plan complete')
            return
        name=trial['name']
        dest=Path('runs')/name
        say('trial',trial)
        if 'adopt' in trial:
            record=current()
            assert record['pid']==trial['adopt']
        else:
            record=start(trial)
        try:
            if 'adopt' in trial:
                while alive(trial['client']) and alive(record['pid']):
                    check()
                    time.sleep(4)
            else:
                wait_ready(record)
                measure(name,trial['tiers'])
            confirm(name)
            status='completed' if any(r['label']==name for r in results()) else 'no results'
        except (RuntimeError,TimeoutError,subprocess.CalledProcessError) as exc:
            status=str(exc)
        say(name,status)
        check()
        stop(record)
        (dest/'done').write_text(status)

if __name__=='__main__':
    main()
