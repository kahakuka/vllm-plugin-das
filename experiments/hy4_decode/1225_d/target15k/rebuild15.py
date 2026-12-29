"""Restore overlays from the pinned prior run, without needing its working tree."""
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import tarfile

bundle = Path('../target12k/validated.tar.gz')
assert hashlib.sha256(bundle.read_bytes()).hexdigest() == '3f5192438cdadbbb57381484eb4272fe688b75588e9930be2dd204bee89b49b4'
assert not Path('wide56').exists() and not Path('runs').exists()
with tarfile.open(bundle) as tar:
    keep={'restore.sh','pages44_full.patch','pages44_hashes.json','tiles.json',
          'bench_token_ids.py','lease.py','metrics.py'}
    tar.extractall(members=[m for m in tar if m.name in keep or m.name.startswith('lt_wide/')],filter='data')
subprocess.run(['bash','restore.sh','pages44','wide56'],check=True)
for path,sha in json.loads(Path('pages44_hashes.json').read_text()).items():
    assert hashlib.sha256((Path('wide56')/path).read_bytes()).hexdigest()==sha
for dest in ['wide56','profile52','k5','profile78','small5','profile48','fast48','gather48','cap24k5','split48','chain48','mix48','stack48','idx48','mask48','six48','ag48','agmask48']:
    if dest != 'wide56':
        base = 'k5' if dest in ('profile78','small5') else 'wide56'
        if dest in ('gather48','cap24k5','split48'):
            base = 'fast48'
        if dest == 'chain48':
            base = 'gather48'
        if dest == 'mix48':
            base = 'chain48'
        if dest == 'stack48':
            base = 'mix48'
        if dest in ('mask48','six48'):
            base = 'split48'
        if dest == 'ag48':
            base = 'six48'
        if dest == 'agmask48':
            base = 'ag48'
        if dest == 'idx48':
            base = 'stack48'
        shutil.copytree('small5' if dest in ('profile48','fast48') else base,dest,symlinks=True)
    if dest == 'stack48':
        subprocess.run(['patch','--batch','--fuzz=0','-p1','-d',dest],
                       input=Path('split48.patch').read_bytes(),check=True)
    subprocess.run(['patch','--batch','--fuzz=0','-p1','-d',dest],
                   input=Path('mask48.patch' if dest == 'agmask48' else dest+'.patch').read_bytes(),check=True)
    if dest == 'chain48':
        shutil.copyfile('ihc48.py','chain48/hcu_vllm_das/ihc48.py')
    if dest == 'mix48':
        shutil.copyfile('gate48.py','mix48/hcu_vllm_das/gate48.py')
Path('runs').mkdir()
Path('logs/profile52').mkdir(parents=True)
Path('logs/profile78').mkdir()
Path('logs/profile48').mkdir()
Path('payloads').symlink_to('../payloads',target_is_directory=True)
assert Path('payloads/ready').is_file()
shutil.copyfile('plan_run.json','plan.json')
