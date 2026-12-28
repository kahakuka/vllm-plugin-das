"""Build a diagnostic-only rank 0 trace of the 40-row decode path."""
from pathlib import Path
import shutil
import subprocess

dest = Path('wide_ticks')
shutil.copytree('wide', dest, symlinks=True,
                ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
patch = Path('../ticks.patch').read_text()
patch = patch[patch.index('--- overlay/hcu_vllm_das/models/hy_v4_flash/dfly_speculator.py'):]
subprocess.run(['patch', '--batch', '--fuzz=0', '-p1', '-d', str(dest)],
               input=patch, text=True, check=True)

def edit(name, old, new):
    path = dest / 'hcu_vllm_das' / name
    text = path.read_text()
    assert text.count(old) == 1
    text = text.replace(old, new)
    compile(text, str(path), 'exec')
    path.write_text(text)

edit('models/hy4_standard/model.py', 'self.dfly_enabled = (',
     'from ...stamp import attach\n        attach(self, vllm_config)\n        self.dfly_enabled = (')
edit('stamp.py', 'cfg.parallel_config.data_parallel_rank != 0',
     'torch.distributed.get_rank() != 0')
edit('stamp.py', "f'ticks_", "f'wide_ticks_")
