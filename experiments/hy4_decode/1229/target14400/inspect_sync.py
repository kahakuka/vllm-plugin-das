"""Compare time of first fault and the first kernel recorded by the driver for this experiment."""
from pathlib import Path
import re
import sys
for stamp in sys.argv[1:]:
    f=Path('logs/d_20261230_'+stamp+'.log')
    t=f.read_text(errors='ignore')
    files=sorted(set(Path(p) for p in re.findall(r'/var/log/hymgr//1stVMFaultAnalysis_\d+_\d+\.txt',t)),key=lambda p:p.stem.split('_')[-1])
    print(stamp,len(files))
    for path in files:
        _,pid,ts=path.stem.split('_')
        who=re.search(r'Worker_DP(\d+)_TP(\d+)_EP(\d+) pid='+pid,t)
        if not who or not path.exists():
            continue
        s=path.read_text(errors='ignore')
        kernels=re.findall(r'kernel name: (\S+)',s)
        print('fault',ts,'ep',who[3], kernels[0][:88] if kernels else 'empty')
    for x in [r'^.{0,180}HY4 EP IPC active after warmup',r'^.{0,180}HY4 EP16 capture synchronized \d+',r'^.{0,180}HY4 DecodeBench DFly FULL replay active']:
        match=re.search(x,t,re.M)
        if match:print(match[0][:180])
