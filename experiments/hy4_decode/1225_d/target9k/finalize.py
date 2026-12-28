"""Recheck accepted client runs and export only the changed source files."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from report import read

passed=json.loads(Path('confirmed.json').read_text())
assert passed and all(r['tier']==passed[0]['tier'] for r in passed)
name=passed[0]['label'].split('_confirm')[0]
tier=passed[0]['tier']
rows=[]
for result in passed:
    assert result['waves']==10 and result['pass'] and result['mean_tpot_ms']<25 and result['tpm']>=9000
    run=Path('runs')/result['label']
    folder=run/('c'+tier)
    assert json.loads((folder/'summary.json').read_text())==result
    assert json.loads((run/'service.json').read_text())==json.loads((Path('runs')/name/'service.json').read_text())
    rows.append(read(folder/'summary.json'))
subprocess.run(['python3','report.py'],check=True)
for filename,sha in json.loads(Path(name+'_hashes.json').read_text()).items():
    source=Path(name)/filename
    assert hashlib.sha256(source.read_bytes()).hexdigest()==sha
    dest=Path('source')/name/filename
    dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(source,dest)
with open('all.csv',encoding='utf-8-sig') as f:
    header=next(csv.reader(f))
with open('confirmed.csv','w',encoding='utf-8-sig',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(header)
    writer.writerows(rows)
for row in rows:
    print(row)
print('Verified full client and server records and exported',name)
