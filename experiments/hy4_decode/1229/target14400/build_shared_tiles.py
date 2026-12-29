"""Select exact graph-only tiles for the shared-expert INT8 fallback."""
from pathlib import Path
import ast
import shutil
import sys

src,dst=sys.argv[1:]
assert src in ('side60','side66','side72','duo60','joint66','joint72')
rows=int(src[-2:])//2
assert dst=='mix'+src[-2:]
log=Path('logs/tune_shared.log').read_text()
assert 'verified six projections' in log
plans={}
for line in log.splitlines():
    if not line.startswith(f'exact {rows} '):
        continue
    _,m,n,k,data=line.split(maxsplit=4)
    times=ast.literal_eval(data)
    tile,us=min((pair for pair in times if pair[0]!='vendor'),key=lambda x:x[1])
    assert times[0][0]=='()' and us<times[0][1]*.96
    plans[int(m),int(n),int(k)]=ast.literal_eval(tile)
assert set(plans)=={(rows,4096,6144),(rows,6144,2048)}
shutil.copytree(src,dst,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
p=Path(dst)/'hcu_adapter/bridges/vllm_scaled_mm.py'
assert not p.is_symlink()
s=p.read_text()
a='                    # Never enter the installed legacy INT8 dispatch'
assert s.count(a)==1
s=s.replace(a,f'''                        tile = {plans!r}.get((A.shape[0], B.shape[1], A.shape[1]))
                        if (tile and torch.cuda.is_current_stream_capturing()
                                and A.is_contiguous() and B.t().is_contiguous()
                                and As.dtype == Bs.dtype == torch.float32
                                and As.numel() == A.shape[0] and Bs.numel() == B.shape[1]):
                            from vllm.logger import init_logger
                            init_logger("vllm.hy4.shared").info_once(f"HY4 shared INT8 tile {{tile}}")
                            return original(A, B, As, Bs, out_dtype, bias, *tile, use_heuristic=False)
'''+a)
compile(s,str(p),'exec')
p.write_text(s)
print(src,dst,plans)
