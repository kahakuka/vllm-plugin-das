"""Enable the adapter's bounded ByteLevel priming only in the selected trial."""
from pathlib import Path
import difflib
import subprocess

path = Path('serve_d_126.sh')
text = path.read_text()
old = 'export VLLM_HCU_ENABLE_BYTELEVEL_DETOKENIZER_TAIL=0'
assert text.count(old) == 1
updated = text.replace(old, '''export VLLM_HCU_ENABLE_BYTELEVEL_DETOKENIZER_TAIL="${D_TAIL:-0}"
if [[ "${D_TAIL:-0}" == 1 ]]; then
  export HCU_ADAPTER_VLLM_REQUIRED_CAPABILITIES="${HCU_ADAPTER_VLLM_REQUIRED_CAPABILITIES},bytelevel-prompt-tail"
fi''')
subprocess.run(['bash','-n'], input=updated, text=True, check=True)
path.write_text(updated)
Path('tail.patch').write_text(''.join(difflib.unified_diff(
    text.splitlines(True), updated.splitlines(True), 'a/'+str(path), 'b/'+str(path))))
