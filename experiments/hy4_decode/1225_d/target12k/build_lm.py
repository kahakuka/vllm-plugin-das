"""Enable the two measured BF16 projection schedules for the TP2 overlay."""
import difflib
from pathlib import Path
from shutil import copytree, ignore_patterns

bench = Path('head_bench.txt').read_text().splitlines()
for m, bm in ((11, 16), (44, 64)):
    line, = [s for s in bench if s.startswith(f'{m} ({bm}, 64, 128, 2, 1) ')]
    assert line.endswith('identical True max_abs 0.0')

copytree('moelt', 'lm44', symlinks=True, ignore=ignore_patterns('__pycache__', '*.pyc'))
root = Path('lm44/vllm/model_executor/layers')
source = Path('tune_head.py').read_text()
kernel = source[source.index('import torch'):source.index('def bench(')]
kernel = kernel.replace('from lease import check\n', '') + '''
_seen = set()


def apply(a, w):
    m = a.shape[0]
    use = (m in (11, 44) and a.shape[1] == 6144 and w.shape == (60416, 6144)
           and a.dtype == w.dtype == torch.bfloat16 and a.is_cuda
           and a.is_contiguous() and w.is_contiguous())
    if not use:
        return torch.mm(a, w.t(), out_dtype=torch.float32)
    y = project(a, w, 16 if m == 11 else 64, 64, 128, 2, 1)
    if m not in _seen:
        if not torch.cuda.is_current_stream_capturing():
            ref = torch.mm(a, w.t(), out_dtype=torch.float32)
            if not torch.equal(y, ref):
                raise RuntimeError("HY4 projection mismatch")
            print("HY4 lm44 verified", m, flush=True)
        else:
            print("HY4 lm44 captured", m, flush=True)
        _seen.add(m)
    return y
'''
path = root / 'logits_processor.py'
old = path.read_text()
anchor = '            logits = torch.mm(flat, lm_head.weight.t(), out_dtype=self.head_dtype)'
assert old.count(anchor) == 1
new = old.replace(anchor, '''            from .hy4_head import apply
            logits = apply(flat, lm_head.weight)''')
patch = ''
for p, before, after in [(root / 'hy4_head.py', '', kernel), (path, old, new)]:
    compile(after, str(p), 'exec')
    patch += ''.join(difflib.unified_diff(before.splitlines(True), after.splitlines(True),
                                         'a/' + str(p) if before else '/dev/null', 'b/' + str(p)))
    p.write_text(after)
Path('lm44.patch').write_text(patch)

