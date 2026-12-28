from lease import check, END, MARK
import os, time, re, subprocess, sys
from datetime import datetime
import socket

def wait_free():
    idle_since = None
    while time.time() < END - 420:
        check()
        mem = list(map(int,re.findall(r'Used Memory \(MiB\): (\d+)',subprocess.check_output(['rocm-smi','--showmeminfo','vram'],text=True))))
        print(datetime.now(),mem,flush=True)
        with socket.socket() as s:
            if len(mem)==16 and max(mem)<100 and s.connect_ex(('127.0.0.1',29330))!=0:
                if idle_since is None:
                    idle_since = time.monotonic()
                if time.monotonic() - idle_since >= 8:
                    return
            else:
                idle_since = None
        time.sleep(10)
    raise SystemExit("Insufficient time for another startup")

if __name__=="__main__":
    wait_free()
    for k in ('HIP_VISIBLE_DEVICES','HCU_ADAPTER_HOST','VLLM_PLUGINS'):
        os.environ.pop(k,None)
    os.execvp('python3',['python3','launch_126.py','d'])
