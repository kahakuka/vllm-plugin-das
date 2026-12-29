"""Use the verified early notification transport with a per-size startup rendezvous."""
from pathlib import Path
import ast
import shutil
import subprocess
import sys

src, name = sys.argv[1:]
assert (src,name) in [('focus60','notify60'),('focus66','notify66')]
checks=Path('logs/check_peer19.log').read_text().splitlines()
assert 'verified EP16' in checks and sum('errors [0, 0, 0]' in s for s in checks)==8
line,=(s for s in Path('logs/route19_shared.log').read_text().splitlines() if s.startswith('verified 16 ranks, 154 layers, native/peer16/peer19 ms '))
pairs=ast.literal_eval(line[line.index('[['):])
assert len(pairs)==2 and all(after<.98*before for _,before,after in pairs)
root=Path(name)
shutil.copytree(src,root,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
p=root/'hcu_vllm_das/peer6.py'
assert not p.is_symlink()
s=Path('peer19.py').read_text().replace('class PeerGroup:', 'class PeerGroup:\n    active = False')
compile(s,str(p),'exec')
p.write_text(s)
subprocess.run([sys.executable,'verify_mailbox.py',name],check=True)
p=root/'vllm/v1/worker/gpu/cudagraph_utils.py'
assert not p.is_symlink()
s=p.read_text()
a='                    # Prepare inputs and get forward function'
assert s.count(a)==1
s=s.replace(a,'''                    # Keep the next eager EP warmup behind the slowest graph instantiation.
                    from hcu_vllm_das.peer6 import PeerGroup
                    if PeerGroup.active and hasattr(PeerGroup, "current"):
                        torch.cuda.synchronize()
                        torch.distributed.barrier(PeerGroup.current.group)
'''+a)
compile(s,str(p),'exec')
p.write_text(s)
