"""Run small isolated kernel checks before the next server opens its devices."""
from lease import check
from pathlib import Path
import json,os,sys,time
current=Path('run_d.json').read_text()
while Path('run_d.json').read_text()==current:
    check()
    time.sleep(2)
check()
os.environ['HIP_VISIBLE_DEVICES']='6'
os.execvp('timeout',['timeout','-k','2','87','python3','-u',sys.argv[1]])
