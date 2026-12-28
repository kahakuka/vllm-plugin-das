"""Install the isolated BMM microbenchmark for an idle-device interval."""
from pathlib import Path
import difflib

p = Path('serve_d_126.sh')
old = p.read_text()
assert old.count('profile_args=()') == 1 and 'D_TUNE_BMM44' not in old
new = old.replace('profile_args=()', '''if [[ ${D_TUNE_BMM44:-0} == 1 ]]; then
  HIP_VISIBLE_DEVICES=3 VLLM_PLUGINS=none HCU_ADAPTER_HOST=none python3 -u tune_bmm44.py >logs/tune_bmm44.log 2>&1 || echo "See logs/tune_bmm44.log"
  HIP_VISIBLE_DEVICES=3 VLLM_PLUGINS=none HCU_ADAPTER_HOST=none python3 -u tune_head_more.py >logs/tune_head_more.log 2>&1 || echo "See logs/tune_head_more.log"
  python3 lease.py check
fi
profile_args=()''')
Path('bmm44_hook.patch').write_text(''.join(difflib.unified_diff(old.splitlines(True),
    new.splitlines(True), 'a/' + str(p), 'b/' + str(p))))
p.write_text(new)
