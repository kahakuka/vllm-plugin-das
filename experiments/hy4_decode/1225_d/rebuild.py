"""Recreate a tested overlay using this container's original Python packages."""
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

root=Path(__file__).resolve().parent
site=Path(sysconfig.get_path('purelib'))
order=['connector','split','ragged','grouped','resident','native4','blocks','mapped','heads']
name,dest=sys.argv[1:]
extras={
    'mapm16_p32':['m16_p32'], 'mapm32_p64':['m32_p64'],
    'dual':['dual'], 'dual2':['dual2'], 'join2':['join2'], 'head16':['heads','m16_p32'],
}
if name in extras:
    steps=order[:order.index('mapped')+1]+extras[name]
else:
    steps=order[:order.index(name)+1]
dest=Path(dest)
dest.mkdir()
for package,start in [('hcu_vllm_das','connector'),('hcu_adapter','ragged'),('vllm','native4')]:
    if start in steps:
        shutil.copytree(site/package,dest/package,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
for step in steps:
    subprocess.run(['patch','-s','--batch','-p1','-i',root/(step+'.patch')],cwd=dest,check=True)
