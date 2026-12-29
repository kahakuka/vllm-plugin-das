import csv
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from report import read

name = sys.argv[1]
dest = Path('runs')/name
assert (dest/'done').read_text()=='completed'
summaries = sorted(dest.glob('*/summary.json'))
confirm = Path('runs')/(name+'_confirm')
summaries.extend(confirm.glob('*/summary.json'))
rows = [read(p) for p in summaries]
subprocess.run(['python3','report.py'],check=True)
with open('all.csv',encoding='utf-8-sig') as f:
    header=next(csv.reader(f))
with open(name+'.csv','w',encoding='utf-8-sig',newline='') as f:
    csv.writer(f).writerows([header]+rows)
with open('logs/verify_'+name+'.log','w') as f:
    subprocess.run(['python3','verify_k5.py',*[str(p.parent) for p in summaries if not p.parent.name.endswith('x1')]],stdout=f,check=True)
service = Path(json.loads((dest/'service.json').read_text())['log'])
with tarfile.open(name+'.tar.gz','w:gz') as tar:
    tar.add(service,arcname='logs/'+service.name)
    for item in (dest,confirm,Path('logs')/(name+'.log'),Path('logs')/(name+'_confirm.log'),Path('logs/verify_'+name+'.log')):
        if item.exists():
            tar.add(item)
print(name,[(r[1],round(r[6],4),round(r[10],2)) for r in rows])
