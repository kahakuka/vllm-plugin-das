"""Use the verified 36-row split-K and down tile for graph fallback only."""
from pathlib import Path
import ast
import shutil
import py_compile
src=Path('twin72')
dst=Path('shard72')
times={}
log=Path('logs/split36.log').read_text()
assert 'verified both shared splits 36' in log
for line in log.splitlines():
    if line.startswith('exact 36 '):
        _,m,n,k,data=line.split(maxsplit=4)
        times[int(n)]=dict(ast.literal_eval(data))
for n,key in ((4096,'(64,64,128,2,2,16,4)'),(6144,'(32,64,128)')):
    assert times[n][key]<times[n]['()']*.96
shutil.copytree(src,dst,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
shutil.copyfile('shared_split72.py',dst/'hcu_adapter/kernels/shared_split72.py')
p=dst/'hcu_adapter/bridges/vllm_scaled_mm.py'
assert not p.is_symlink() and p.resolve().is_relative_to(dst.resolve())
s=p.read_text()
anchor='                        optimized = try_int8_scaled_mm(A, B.t(), sa, sb)'
assert s.count(anchor)==1
s=s.replace('    native_warmed_devices = set()','    native_warmed_devices = set()\n    shared_verified = set()')
s=s.replace(anchor,'''                        n, k = B.shape[1], A.shape[1]
                        if (A.shape[0] == 36 and (n, k) in ((4096, 6144), (6144, 2048))
                                and A.is_contiguous() and B.t().is_contiguous()
                                and As.numel() == 36 and Bs.numel() == n
                                and As.dtype == Bs.dtype == torch.float32):
                            from hcu_adapter.kernels.shared_split72 import run
                            from vllm.logger import init_logger
                            key = (A.device, n)
                            capturing = torch.cuda.is_current_stream_capturing()
                            if (key in shared_verified) == capturing:
                                if n == 4096:
                                    result = run(A, B.t(), sa, sb, 64, 64, 128, 2, 2, 16, 4)
                                else:
                                    result = original(A, B, As, Bs, out_dtype, bias,
                                                      32, 64, 128, use_heuristic=False)
                                if capturing:
                                    init_logger("vllm.hy4.shared").info_once(f"HY4 shared tile captured {n}")
                                    return result
                                if not result.equal(original(A, B, As, Bs, out_dtype, bias)):
                                    raise RuntimeError(f"HY4 shared tile mismatch {n}")
                                shared_verified.add(key)
                                init_logger("vllm.hy4.shared").info_once(f"HY4 shared tile verified {n}")
'''+anchor)
p.write_text(s)
py_compile.compile(str(p),doraise=True)
