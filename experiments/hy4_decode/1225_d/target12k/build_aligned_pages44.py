"""Combine the two independent scheduler and block-pool changes, checking both orders."""
from pathlib import Path
import shutil
import subprocess
import tempfile


def apply(directory, patch):
    subprocess.run(['patch', '--batch', '-p1', '--fuzz=0', '--no-backup-if-mismatch',
                    '-i', str(Path(patch).resolve())], cwd=directory, check=True)


dest = Path('aligned_pages44')
shutil.copytree('pages44', dest, symlinks=True, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
apply(dest, 'align44.patch')
core = Path('vllm/v1/core')
paths = [core / f for f in ['sched/scheduler.py', 'block_pool.py', 'single_type_kv_cache_manager.py']]
with tempfile.TemporaryDirectory() as tmp:
    for path in paths:
        (Path(tmp) / path).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(Path('align44') / path, Path(tmp) / path)
    apply(tmp, 'pages44.patch')
    for path in paths:
        data = (dest / path).read_bytes()
        assert data == (Path(tmp) / path).read_bytes()
        compile(data, str(path), 'exec')
sched = (dest / paths[0]).read_text()
assert sched.count('HY4 aligned D admissions active') == 1
assert sched.count('HY4 startup-fill page preference active') == 1
