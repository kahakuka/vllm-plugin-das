"""Use the faster, verified HIPC launch for the 72-row graph only."""
import difflib
import json
from pathlib import Path
import shutil

config = dict(MODE=1322, PERSISTENT_MULTIPLIER=6)
assert json.loads(Path('hipc72.json').read_text()) == [config,config]
assert Path('logs/tp72.ok').exists() and 'verified mask72' in Path('logs/check_mask72.log').read_text()
out = Path('hipc72')
shutil.copytree('wide72', out, symlinks=True, ignore=shutil.ignore_patterns('__pycache__'))
name = 'hcu_vllm_das/hy4_ll_experts.py'
p = out/name
src = p.read_text()
anchor = '        if hint == 16 and out.shape[:2] == (16, 768):'
assert src.count(anchor)==1
new = src.replace(anchor, """        if hint == 32 and out.shape[:2] == (16, 1152):
            shape = (out.shape[2], a[0].shape[2])
            if shape in ((4096, 6144), (6144, 2048)):
                config = {'MODE': 1322, 'PERSISTENT_MULTIPLIER': 6}
                logger.info_once(f'HY4 K5 HIPC72 active {shape} {config}')
                return ops.gemm_masked(a, b, out, counts, hint, config=config)
""" + anchor)
compile(new,name,'exec')
p.write_text(new)
Path('hipc72.patch').write_text(''.join(difflib.unified_diff(
    src.splitlines(True),new.splitlines(True),'a/'+name,'b/'+name,n=0)))
