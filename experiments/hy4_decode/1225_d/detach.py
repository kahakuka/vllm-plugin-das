from lease import ROOT, MARK, check
import subprocess, os, sys
check()
os.environ.update({MARK:str(ROOT),'HCU_ADAPTER_HOST':'none','VLLM_PLUGINS':'none','HIP_VISIBLE_DEVICES':'-1','NO_PROXY':'*'})
with open(ROOT / 'logs' / (sys.argv[1]+'.log'),'xb') as log:
    p=subprocess.Popen(['python3','-u',*sys.argv[2:]],cwd=ROOT,start_new_session=True,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
print(p.pid)
