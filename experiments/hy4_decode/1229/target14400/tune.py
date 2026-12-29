"""Run D-only trials sequentially. Read plan.json again after each variant."""
import json
import os
import signal
import subprocess
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from lease import check, owned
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
    assert trial['k']==5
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
    from report import read
    valid = [r for r in results() if r['label']==name and r['latency_ok'] and r['waves']==3
             and r['k_effective']==5 and r['cards']==16 and r['dp']==8 and r['mean_tpot_ms']<25]
    if not valid:
        return
    best = max(valid,key=lambda r:r['tpm'])
    if best['tpm']<9050 and any(r['waves']==10 and r['latency_ok'] and r['tpm']>=best['tpm']
                                for r in results()):
        return
    tier = ('slot' if best['fixed_slots'] else '') + str(best['concurrency'])+'x10'
    label = name+'_confirm'
    measure(label,[tier])
    path = Path('runs')/label/('c'+tier)/'summary.json'
    read(path)
    row = json.loads(path.read_text())
    if row['latency_ok']:
        subprocess.run(['python3','record_best.py',str(path.parent)],check=True)
    stage = Path('stage_12000.json')
    if row.get('stage_12000') and not stage.exists():
        stage.write_text(json.dumps(row,indent=2))
        say('verified 12000 K5 pass',name,tier)
    if row['pass']:
        assert stage.exists()
        Path('confirmed.json').write_text(json.dumps(row,indent=2))
        say('verified 14000 K5 pass',name,tier)
        Path('STOP').touch()

def main():
    while True:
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
            status='completed' if any(r['label']==name for r in results()) else 'no results'
        except (RuntimeError,TimeoutError,subprocess.CalledProcessError) as exc:
            status=str(exc)
        say(name,status)
        check()
        stop(record)
        (dest/'done').write_text(status)

if __name__=='__main__':
    main()
