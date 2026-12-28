"""Prepare independent 12k trials from the previously validated sgate run."""
from pathlib import Path
import hashlib
import json
import shutil

if any(Path(name).exists() for name in ('controller.lock','wide','run_d.json','STOP')):
    raise SystemExit('Use a fresh trial directory')
baseline = Path('../target9k')
for name in ('bench_token_ids.py', 'detach.py', 'launch_126.py', 'metrics.py', 'report.py',
             'stop.py', 'serve_d_126.sh', 'sweep.py', 'lease.py', 'tune.py', 'wait_free.py',
             'tiles.json', 'tiles_low.json', 'restore.sh', 'sgate_full.patch', 'sgate_hashes.json'):
    shutil.copyfile(baseline / name, name)
for folder in ('logs', 'runs'):
    Path(folder).mkdir(exist_ok=True)
if not Path('payloads').exists():
    Path('payloads').symlink_to('../payloads')
if not Path('ltplans').exists():
    shutil.copytree(baseline / 'ltplans', 'ltplans')

def change(name, old, new):
    path = Path(name)
    text = path.read_text()
    assert text.count(old) == 1, (name, old)
    path.write_text(text.replace(old, new))

for name in ('serve_d_126.sh', 'lease.py'):
    change(name, 'HY4_D_1225_ROOT', 'HY4_D_1228_ROOT')
change('lease.py', 'END = datetime.fromisoformat("2026-12-29T08:00:00+08:00").timestamp()',
       'START = datetime.fromisoformat("2026-12-29T00:30:00+08:00").timestamp()')
change('lease.py', 'time.time() >= END', 'time.time() < START')
change('lease.py', "print('Guard active', datetime.now().astimezone(), 'stop at', datetime.fromtimestamp(END).astimezone())",
       "print('Guard active', datetime.now().astimezone())")
change('lease.py', 'while time.time() < END and not', 'while not')
change('lease.py', 'time.sleep(min(10, max(0, END - time.time())))', 'time.sleep(5)')
change('wait_free.py', 'check, END, MARK', 'check, MARK')
change('wait_free.py', 'while time.time() < END - 420:', 'while True:')
change('wait_free.py', '    raise SystemExit("Insufficient time for another startup")', '')
change('sweep.py', "r['tpm']>=9000", "r['tpm']>=12000 and waves>=10")
change('tune.py', 'check, END, owned', 'check, owned')
change('tune.py', 'while time.time()<END-420:', 'while True:')
p = Path('tune.py')
s = p.read_text()
p.write_text(s[:s.index('def confirm(')] + '''def confirm(name):
    from report import read
    valid = [r for r in results() if r['label']==name and r['latency_ok']]
    if not valid:
        return
    best = max(valid,key=lambda r:r['tpm'])
    tier = ('slot' if best['fixed_slots'] else '') + str(best['concurrency'])+'x10'
    label = name+'_confirm'
    measure(label,[tier])
    path = Path('runs')/label/('c'+tier)/'summary.json'
    read(path)
    row = json.loads(path.read_text())
    if row['pass']:
        Path('confirmed.json').write_text(json.dumps(row,indent=2))
        say('verified 12k pass',name,tier)
        Path('STOP').touch()

''' + s[s.index('def main():'):])
for f in Path('.').glob('*.py'):
    compile(f.read_bytes(), str(f), 'exec')

base = baseline / 'sgate'
if not base.exists():
    import subprocess
    subprocess.run(['bash','restore.sh','sgate'],check=True)
    base = Path('sgate')
for name, sha in json.loads(Path('sgate_hashes.json').read_text()).items():
    assert hashlib.sha256((base/name).read_bytes()).hexdigest()==sha,name
shutil.copytree(base, 'wide', symlinks=True, ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
change('wide/hcu_vllm_das/hy4_d576.py', 'q.shape[0] <= 32', 'q.shape[0] <= 48')
plan = []
for label, seq, queues, mapping, tiers in [
    ('wide40',10,2,'tiles.json',['80x3','slot80x3','64x3']),
    ('wide48',12,2,'tiles.json',['96x3','slot80x3','slot72x3']),
    ('wide40low',10,2,'tiles_low.json',['slot80x3','72x3','64x3']),
    ('wide40q4',10,4,'tiles.json',['80x3','slot72x3','64x3']),
]:
    env = dict(D_OVERLAY='wide', D_TP='2', D_DP='8', D_APIS='8', D_MAP=mapping,
               D_DRAFT_EAGER='false', D_QUEUES=str(queues), D_INTERVAL='4')
    plan.append(dict(name=label,k=3,seq=seq,env=env,tiers=['16x1',*tiers]))
Path('plan.json').write_text(json.dumps(plan,indent=2))

