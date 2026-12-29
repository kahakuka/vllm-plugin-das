"""Port the verified EP16 rendezvous to the 12-slot configuration."""
from pathlib import Path
import shutil

root=Path('stable72')
paths=['hcu_vllm_das/peer6.py','vllm/v1/worker/gpu_worker.py','vllm/v1/worker/gpu/cudagraph_utils.py']
for p in paths:
    assert (Path('focus66')/p).read_bytes()==(Path('focus72')/p).read_bytes(),p
shutil.copytree('focus72',root,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
for p in paths:
    assert not (root/p).is_symlink()
    shutil.copyfile(Path('stable66')/p,root/p)
