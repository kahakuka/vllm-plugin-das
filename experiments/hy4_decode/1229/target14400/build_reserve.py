"""Reserve vendor handles before capturing the many piecewise decode segments."""
from pathlib import Path
import shutil
import sys
src,dst=sys.argv[1:]
assert src in ('prefetch60','return60') and Path(dst).name==dst
shutil.copytree(src,dst,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
cpp=Path(dst)/'hcu_adapter/kernels/int8_scaled_mm_cpp.cpp'
assert not cpp.is_symlink()
s=cpp.read_text()
a='            while(spares.size()<capture_spares_per_stream'
assert s.count(a)==1
s=s.replace(a,'''            // Piecewise graphs keep a separate handle for each segment.
            const size_t reserve=((m==54 || m==60 || m==66)
                && n==10816 && k==6144) ? 96 : capture_spares_per_stream;
            while(spares.size()<reserve''')
cpp.write_text(s)
py=cpp.with_suffix('.py')
assert not py.is_symlink()
s=py.read_text().replace('_q_verified=set()', '_q_verified=set()\n_graph_counts={}')
a="            init_logger('vllm.hy4.proj').info_once(f'HY4 graph projection {key} hipBLASLt={result}')"
assert s.count(a)==1
s=s.replace(a,'''            count = _graph_counts.get((key,result),0)+1
            _graph_counts[key,result] = count
            if count in (1, 4, 16, 64, 77, 96, 128, 154):
                init_logger('vllm.hy4.proj').info_once(
                    f'HY4 graph projection {key} hipBLASLt={result} count={count}')''')
compile(s,str(py),'exec')
py.write_text(s)
