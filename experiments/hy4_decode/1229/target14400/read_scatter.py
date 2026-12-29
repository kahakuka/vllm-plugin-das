"""Recover complete TP2 probe lines if NCCL stderr interrupted a stdout write."""
from pathlib import Path
from statistics import median
import re
s=Path("logs/scatter_wall.log").read_text()
s=re.sub(r'(?:WARNING: Logging before InitGoogleLogging|I1230 \d\d:\d\d:\d\d\.\d+ \d+ ProcessGroupNCCL.cpp:).*\n','',s)
rows={}
for line in s.splitlines():
    if line.startswith("exact "):
        _,gpu,m,a,b=line.split()
        rows[int(gpu),int(m)]=float(a),float(b)
assert len(rows)==40 and 'Traceback' not in s
for m in (24,27,30,33,36):
    old,new=map(median,zip(*(rows[g,m] for g in range(0,16,2))))
    print(m,old,new,round((1-new/old)*100,1))
    assert new<.98*old
