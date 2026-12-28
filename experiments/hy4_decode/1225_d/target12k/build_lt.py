"""Stage isolated wide GEMM plans and an odd-shard variant on the D node."""
from pathlib import Path
from shutil import copytree, ignore_patterns
import difflib

def change(path, before, after):
    text = path.read_text()
    assert text.count(before) == 1
    updated = text.replace(before, after)
    if path.suffix == '.py':
        compile(updated, str(path), 'exec')
    path.write_text(updated)
    return ''.join(difflib.unified_diff(text.splitlines(True), updated.splitlines(True),
                                        'a/'+str(path), 'b/'+str(path)))

copytree('odd', 'oddlt', symlinks=True, ignore=ignore_patterns('__pycache__','*.pyc'))
diff = change(Path('oddlt/hcu_adapter/kernels/int8_scaled_mm_cpp.py'),
              "parents[3]/'ltplans'", "parents[3]/'lt_wide'")
diff += change(Path('serve_d_126.sh'), 'profile_args=()', '''if [[ ${D_TUNE_INT8:-0} == 1 && ! -d lt_wide ]]; then
  HIP_VISIBLE_DEVICES=3 VLLM_PLUGINS=none HCU_ADAPTER_HOST=none python3 -u tune_wide.py >logs/tune_wide.log 2>&1
fi
profile_args=()''')
Path('oddlt.patch').write_text(diff)
