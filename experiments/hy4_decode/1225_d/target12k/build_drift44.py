"""Repeat the on-device timing experiment with the optimized Q and vocabulary head."""
from pathlib import Path
import difflib
import shutil

base = Path('qlm')
dest = Path('drift44')
shutil.copytree(base, dest, symlinks=True, ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
with open('drift44.patch','w') as patch:
    for line in Path('moe_ticks.patch').read_text().splitlines():
        if not line.startswith('+++ b/'):
            continue
        rel = line[6:]
        old = base/rel
        source = old.read_text() if old.exists() else ''
        original = Path('moelt')/rel
        assert source == (original.read_text() if original.exists() else '')
        text = (Path('moe_ticks')/rel).read_text()
        if rel.endswith('/stamp.py'):
            text = text.replace("Path('logs')/", "Path('logs/drift44')/")
            assert text.count("Path('logs/drift44')/") == 2
        compile(text,rel,'exec')
        assert not (dest/rel).is_symlink()
        (dest/rel).write_text(text)
        patch.writelines(difflib.unified_diff(source.splitlines(True),text.splitlines(True),
                         'a/'+rel if old.exists() else '/dev/null','b/'+rel))
Path('logs/drift44').mkdir(exist_ok=True)
