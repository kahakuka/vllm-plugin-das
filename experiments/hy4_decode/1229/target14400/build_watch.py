"""Re-instrument the high concurrency run with the updated EP16 watchdog."""
from pathlib import Path
import shutil

root=Path('watch72')
shutil.copytree('trace72',root,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
def edit(rel,*pairs):
    p=root/rel
    assert not p.is_symlink()
    s=p.read_text()
    for a,b in pairs:
        assert a in s
        s=s.replace(a,b)
    compile(s,str(p),'exec')
    p.write_text(s)
edit('hcu_vllm_das/peer6.py',('libpeer16','libpeer20'),
     ('lib.gather_ep.argtypes=[P]*4','lib.gather_ep.argtypes=[P,I]+[P]*3'),
     ('lib.gather_ep(self.peers,y','lib.gather_ep(self.peers,self.rank,y'))
edit('hcu_vllm_das/stamp.py', ('logs/trace72','logs/watch72'))
p=Path('vllm/v1/worker/gpu/cudagraph_utils.py')
assert (root/p).read_bytes()==(Path('focus60')/p).read_bytes()
shutil.copyfile(Path('notify60')/p,root/p)
Path('logs/watch72').mkdir(exist_ok=True)
Path('read_watch72.py').write_text(Path('read_trace72.py').read_text().replace('logs/trace72','logs/watch72'))
