"""Generate a 352-row map only for its own trial, after diagnostic traces exist."""
from pathlib import Path
import difflib

p = Path('serve_d_126.sh')
old = p.read_text()
assert old.count('profile_args=()') == 1 and 'place44.py' not in old
new = old.replace('profile_args=()', '''if [[ ${D_MAP:-} == tiles44.json ]]; then
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -u place44.py measured >logs/place44_map.log 2>&1
  python3 lease.py check
fi
profile_args=()''')
Path('place44_hook.patch').write_text(''.join(difflib.unified_diff(old.splitlines(True),
    new.splitlines(True), 'a/' + str(p), 'b/' + str(p))))
tmp = p.with_suffix('.tmp')
tmp.write_text(new)
tmp.chmod(p.stat().st_mode)
tmp.replace(p)
