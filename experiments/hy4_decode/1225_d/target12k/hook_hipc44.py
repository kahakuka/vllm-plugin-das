from pathlib import Path
import difflib
import subprocess

script = Path('serve_d_126.sh')
s = script.read_text()
assert s.count('profile_args=()') == 1 and 'D_TUNE_HIPC44' not in s
new = s.replace('profile_args=()', '''if [[ ${D_TUNE_HIPC44:-0} == 1 ]]; then
  HIP_VISIBLE_DEVICES=3 VLLM_PLUGINS=none HCU_ADAPTER_HOST=none python3 -u tune_hipc44.py >logs/tune_hipc44.log 2>&1 || echo "See logs/tune_hipc44.log"
  python3 lease.py check
fi
profile_args=()''')
tmp = script.with_suffix('.tmp')
tmp.write_text(new)
tmp.chmod(script.stat().st_mode)
subprocess.run(['bash', '-n', str(tmp)], check=True)
Path('hipc44_hook.patch').write_text(''.join(difflib.unified_diff(
    s.splitlines(True), new.splitlines(True), 'a/'+str(script), 'b/'+str(script))))
tmp.replace(script)
