"""Collect per-rank expert counts, target stages and DFly timings in one diagnostic run."""
from pathlib import Path
from shutil import copytree, ignore_patterns
import difflib
import subprocess

dest = Path('moe_ticks')
copytree('moelt', dest, symlinks=True, ignore=ignore_patterns('__pycache__', '*.pyc'))
base = dest / 'hcu_vllm_das'
patch = Path('../skew.patch').read_text()
patch = patch[patch.index('--- native4/hcu_vllm_das/models/hy_v4_flash/dfly_speculator.py'):]
subprocess.run(['patch', '--batch', '--fuzz=0', '-p1', '-d', str(dest)],
               input=patch, text=True, check=True)
model = base / 'models/hy4_standard/model.py'
src = model.read_text()
assert src.count('self.dfly_enabled = (') == 1
model.write_text(src.replace('self.dfly_enabled = (',
    'from ...stamp import attach\n        attach(self, vllm_config)\n        self.dfly_enabled = ('))
stamp = base / 'stamp.py'
src = stamp.read_text()
assert 'rank=cfg.parallel_config.data_parallel_rank' in src
src = src.replace('rank=cfg.parallel_config.data_parallel_rank','rank=torch.distributed.get_rank()')
src = src.replace("f'skew", "f'stages44_").replace("f'eload", "f'loads44_")
stamp.write_text(src + '''

def draft_tick(slot):
    if buf is not None:
        tick[(1,)](buf, cursor, 78 * 16 + slot, False, num_warps=1)
''')

draft = base / 'models/hy_v4_flash/dfly_speculator.py'
src = draft.read_text()
for a, b in [
    ('        # Core\'s dummy target step', '''        from ...stamp import draft_tick
        draft_tick(1)
        # Core's dummy target step'''),
    ('        embeddings = self.model.embed_input_ids(input_ids)', '''        from ...stamp import draft_tick
        draft_tick(2)
        embeddings = self.model.embed_input_ids(input_ids)'''),
    ('        hidden = self.model(\n', '        draft_tick(3)\n        hidden = self.model(\n'),
    ('        previous = input_ids.view', '        draft_tick(4)\n        previous = input_ids.view'),
    ('            previous = self.sample_fn(step, corrected)', '''            draft_tick(5 + 2 * step)
            previous = self.sample_fn(step, corrected)
            draft_tick(6 + 2 * step)'''),
]:
    assert src.count(a) == 1, a
    src = src.replace(a, b)
draft.write_text(src)
diff = []
for f in [model, draft, base/'moe/ct_w4a8_runtime.py', stamp]:
    compile(f.read_text(), str(f), 'exec')
    rel = f.relative_to(dest)
    old = Path('moelt') / rel
    diff.extend(difflib.unified_diff(old.read_text().splitlines(True) if old.exists() else [],
        f.read_text().splitlines(True), 'a/'+str(rel), 'b/'+str(rel)))
Path('moe_ticks.patch').write_text(''.join(diff))
