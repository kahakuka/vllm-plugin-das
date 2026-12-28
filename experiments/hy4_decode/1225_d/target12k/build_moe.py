"""Install the offline microbench hook, then stage a validated HY4 overlay."""
import difflib
import json
from pathlib import Path
from shutil import copytree, ignore_patterns
import sys


def stage(path, before, after, patch):
    old = path.read_text()
    assert old.count(before) == 1
    new = old.replace(before, after)
    if path.suffix == '.py':
        compile(new, str(path), 'exec')
    patch.write_text(''.join(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                                  'a/' + str(path), 'b/' + str(path))))
    path.write_text(new)


if sys.argv[1:] == ['hook']:
    stage(Path('serve_d_126.sh'), 'profile_args=()', '''if [[ ${D_TUNE_MOE:-0} == 1 && ! -f moe_hints.json ]]; then
  HIP_VISIBLE_DEVICES=3 VLLM_PLUGINS=none HCU_ADAPTER_HOST=none python3 -u tune_moe.py >logs/tune_moe.log 2>&1 || echo "See logs/tune_moe.log"
  python3 lease.py check
fi
profile_args=()''', Path('moe_hook.patch'))
else:
    up, down = json.loads(Path('moe_hints.json').read_text())
    assert up in (4, 8, 14, 16, 32, 56, 84, 128) and down in (4, 8, 14, 16, 32, 56, 84, 128)
    if up == down == 16:
        raise SystemExit('No faster schedule. Keep the existing overlay.')
    copytree('oddlt', 'moelt', symlinks=True, ignore=ignore_patterns('__pycache__', '*.pyc'))
    anchor = 'expect_m=min(expect_m, 128))\n\n'
    stage(Path('moelt/hcu_vllm_das/hy4_ll_experts.py'),
          anchor + '    result = copy(ops)\n    result.clamp_quant_ep = clamp_quant_ep',
          anchor + f'''    def masked(a, b, out, counts, hint):
        # The measured schedules cover the 44-token TP2 decode graph.
        if hint == 16 and out.shape[:2] == (16, 704):
            hint = {{(4096, 6144): {up}, (6144, 2048): {down}}}.get(
                (out.shape[2], a[0].shape[2]), hint)
        return ops.gemm_masked(a, b, out, counts, hint)

    result = copy(ops)
    result.gemm_masked = masked
    result.clamp_quant_ep = clamp_quant_ep''', Path('moelt.patch'))
