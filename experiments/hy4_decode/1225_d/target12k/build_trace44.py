"""Record the actual DP workload before token counts are padded on rank zero."""
import difflib
from pathlib import Path

rel = Path('vllm/v1/worker/gpu/dp_utils.py')
src = (Path('qlm') / rel).read_text()
path = Path('idx44') / rel
assert not path.is_symlink() and path.read_text() == src
a = '    num_tokens_across_dp = tensor[0]'
b = '    return sync_cudagraph_and_dp_padding('
assert src.count(a) == src.count(b) == 1
assert src.rstrip().endswith('allow_skip_drafts=allow_skip_drafts,\n    )')
header = '''import os
import time

_trace_root = os.getenv("HY4_D_1228_ROOT")
_trace_file = None
_trace_counts = None


def _save_trace(desc):
    global _trace_file
    if _trace_file is None:
        _trace_file = open(
            f"{_trace_root}/logs/dp44_{os.getpid()}.csv", "a", buffering=1
        )
    ts, rows = _trace_counts
    print(ts, desc.cg_mode.name, desc.num_tokens, *rows[0], *rows[2], *rows[5],
          sep=",", file=_trace_file)


'''
capture = '''    global _trace_counts
    if (_trace_root and dp_size == 8 and dp_rank == 0 and parallel_config is not None
            and torch.distributed.get_rank() == 0):
        _trace_counts = time.perf_counter_ns(), tensor.tolist()

'''
new = src.replace('@dataclass(frozen=True)',header+'@dataclass(frozen=True)',1)
new = new.replace(a,capture+a).replace(b,b.replace('return ', 'result = ')).rstrip()+'''
    if _trace_counts is not None and parallel_config is not None:
        _save_trace(result[0])
    return result
'''
compile(new,str(rel),'exec')
path.write_text(new)
Path('trace44.patch').write_text(''.join(difflib.unified_diff(
    src.splitlines(True),new.splitlines(True),'a/'+str(rel),'b/'+str(rel))))
