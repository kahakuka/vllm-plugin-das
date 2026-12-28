"""Save replay scripts for manual use on an allocated node. No background processes."""
from pathlib import Path
import json,sys,shlex

name = sys.argv[1]
trial = Path('runs')/name
env = json.loads((trial/'env.json').read_text())
assert env['D_OVERLAY'] == name
assert (Path(name)/'vllm').is_dir() and Path(env['D_MAP']).is_file()
source = (trial/'serve_d_126.sh').read_text()
assert source.count('python3 lease.py check\n')==1
lines = [f'export {k}={shlex.quote(v)}' for k,v in env.items()]
source = source.replace('python3 lease.py check\n', '\n'.join(lines)+'\ntest -d "$D_OVERLAY/vllm" && test -f "$D_MAP" || exit 1\n')
Path(f'serve_{name}.sh').write_text(source)
