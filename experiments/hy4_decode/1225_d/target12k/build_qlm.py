"""Combine bitwise-matching TP2 head tiles with the measured 44-row Q BMM."""
from pathlib import Path
from shutil import copytree, ignore_patterns
import difflib

bench = Path('bmm44_bench.txt').read_text().splitlines()
q, = [s for s in bench if s.startswith('q (64, 128, 64, 4, 1) ')]
assert q.endswith('True 0') and float(q.split()[-3]) < float(bench[0].split()[2])
rows = []
for line in Path('head_more.txt').read_text().splitlines():
    m, base, elapsed, same, error = line.split()
    if same == 'True' and float(error) == 0 and float(elapsed) < float(base) * .98:
        rows.append(int(m))
assert {11, 44} <= set(rows) <= {8, 9, 10, 11, 12, 32, 36, 40, 44, 48}

copytree('lm44', 'qlm', symlinks=True, ignore=ignore_patterns('__pycache__', '*.pyc'))
root = Path('qlm/vllm/model_executor/layers')
changes = []

def stage(path, new):
    old = path.read_text() if path.exists() else ''
    compile(new, str(path), 'exec')
    changes.extend(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                   'a/' + str(path) if old else '/dev/null', 'b/' + str(path)))
    path.write_text(new)

head = root / 'hy4_head.py'
code = head.read_text()
assert code.count('m in (11, 44)') == code.count('16 if m == 11') == 1
stage(head, code.replace('m in (11, 44)', f'm in {tuple(sorted(rows))}')
                .replace('16 if m == 11', '16 if m <= 16'))
src = Path('tune_bmm44.py').read_text()
kernel = src[src.index('import torch'):src.index('from lease')] + src[src.index('@triton.jit'):src.index('if __name__')]
stage(root / 'attention/hy4_q44.py', kernel + '''
_checked = False


def query(a, w, out):
    global _checked
    if not (a.shape == (32, 44, 192) and w.shape == (32, 192, 512)
            and out.shape == (32, 44, 512) and a.is_cuda
            and a.dtype == w.dtype == out.dtype == torch.bfloat16
            and a.stride() == (256, 8192, 1) and w.stride() == (98304, 1, 192)
            and out.stride() == (512, 16384, 1)):
        return torch.bmm(a, w, out=out)
    run(a, w, out, 64, 128, 64, 4, 1)
    if not _checked:
        if not torch.cuda.is_current_stream_capturing():
            ref = torch.empty_like(out)
            torch.bmm(a, w, out=ref)
            if not torch.equal(ref, out):
                raise RuntimeError('HY4 query BMM mismatch')
            print('HY4 Q44 verified', flush=True)
        else:
            print('HY4 Q44 captured', flush=True)
        _checked = True
    return out
''')
mla = root / 'attention/mla_attention.py'
old = mla.read_text()
anchor = '                    torch.bmm(mqa_q_nope, W_UK_T, out=mqa_ql_nope.transpose(0, 1))'
assert old.count(anchor) == 1
stage(mla, old.replace(anchor, '''                    from .hy4_q44 import query
                    query(mqa_q_nope, W_UK_T, out=mqa_ql_nope.transpose(0, 1))'''))
Path('qlm.patch').write_text(''.join(changes))
print('TP2 vocabulary rows', sorted(rows))

