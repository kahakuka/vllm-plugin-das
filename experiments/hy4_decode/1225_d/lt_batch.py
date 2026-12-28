import os,sys,subprocess
from pathlib import Path
sizes=[i for i in range(4,73,4) if len(list(Path('ltplans/gfx938_64').glob(f'{i}_*.plan')))<11]
jobs=[subprocess.Popen(['python3','-u','tune_int8.py',*map(str,sizes[i::5])],
                      env=dict(os.environ,HIP_VISIBLE_DEVICES=str(i))) for i in range(min(5,len(sizes)))]
print([j.wait() for j in jobs])
