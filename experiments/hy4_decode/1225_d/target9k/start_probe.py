import os,sys,json,subprocess
from pathlib import Path
name=sys.argv[1]
assert name in ('base','unset','nopcp')
env={**os.environ,**json.load(open('runs/low4_q2/env.json'))}
s=Path('serve_d_126.sh').read_text().replace('exec vllm serve','exec python3 -u config_probe.py serve')
if name=='unset':
    s=s.replace('export HCU_ADAPTER_VLLM_REQUIRED_CAPABILITIES=hy4-ct-w4a8,hy4-vl,hy4-dfly,hy4-pcp-dfly','unset HCU_ADAPTER_VLLM_REQUIRED_CAPABILITIES')
if name=='nopcp':
    s=s.replace(',hy4-pcp-dfly','')
with open('logs/probe_'+name+'.log','wb') as f:
    print(subprocess.Popen(['bash','-c',s,'./serve_d_126.sh'],env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True).pid)
