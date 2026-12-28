import os,sys,json,subprocess
from pathlib import Path
env={**os.environ,**json.load(open('runs/base64/env.json')), 'D_OVERLAY':'tp2','D_TP':'2','D_DP':'8','D_MAX_SEQS':'8','D_MAX_BATCHED_TOKENS':'32'}
s=Path('serve_d_126.sh').read_text().replace('exec vllm serve','exec python3 -u config_probe.py serve')
subprocess.run(['bash','-c',s,'./serve_d_126.sh'],env=env,check=True)
