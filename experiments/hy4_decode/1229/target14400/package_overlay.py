"""Export a complete patch against the container packages and test a fresh rebuild."""
import difflib
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tempfile

site = Path(sysconfig.get_path('purelib'))
packages = ['hcu_adapter', 'hcu_vllm_das', 'vllm']
name = sys.argv[1]
overlay = Path(name)
assert overlay.is_dir() and overlay.name == name
changes = {}
with open(name+'_full.patch', 'w') as out:
    for package in packages:
        paths = list((overlay/package).rglob('*.py'))
        if package == 'hcu_adapter':
            paths.append(overlay/package/'kernels/int8_scaled_mm_cpp.cpp')
        for path in sorted(paths):
            rel = path.relative_to(overlay)
            base = site/rel
            src = base.read_bytes() if base.exists() else b''
            dst = path.read_bytes()
            if src == dst:
                continue
            if path.suffix=='.py':
                compile(dst,str(rel),'exec')
            changes[str(rel)] = hashlib.sha256(dst).hexdigest()
            out.writelines(difflib.unified_diff(src.decode().splitlines(True),dst.decode().splitlines(True),
                'a/'+str(rel) if base.exists() else '/dev/null','b/'+str(rel)))
with tempfile.TemporaryDirectory(dir='.') as tmp:
    subprocess.run(['bash','restore.sh',name,tmp+'/test'],check=True)
    for package in packages:
        subprocess.run(['diff','-qr','--exclude=__pycache__','--exclude=*.pyc',tmp+'/test/'+package,overlay/package],check=True)
Path(name+'_hashes.json').write_text(json.dumps(changes,indent=2))
print(name,len(changes),'modified or added files. Clean rebuild matches the live overlay.')
