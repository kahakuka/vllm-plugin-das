"""Install only faster, bitwise-validated HY4 M-RoPE shapes."""
from pathlib import Path
import shutil
import sys

src,dst=sys.argv[1:]
assert src in ('pipe60','full60','qwide66') and Path(dst).name==dst
lines=Path('logs/retry_rotary.log').read_text().splitlines()
assert 'complete strided rotary' in lines
best={}
for line in lines:
    if line.startswith('verified '):
        _,neox,m,g,base,opt=line.split()
        key=(int(m),neox=='True')
        if float(opt)<.9*float(base):
            best[key]=min(best.get(key,(float('inf'),0)),(float(opt),int(g)))
plans={k:v[1] for k,v in best.items()}
assert plans
print(plans)
shutil.copytree(src,dst,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
pkg=Path(dst)/'hcu_vllm_das'
shutil.copy2('strided_rotary.py',pkg)
p=pkg/'models/hy4_standard/attention.py'
assert not p.is_symlink()
s=p.read_text()
old='''        q[..., self.qk_nope_head_dim :], k_pe = self.rotary_emb(
            positions, q[..., self.qk_nope_head_dim :], k_pe
        )'''
new='''        rotary = getattr(self.rotary_emb, "rotary", None)
        rows = q.size(0)
        neox = getattr(rotary, "is_neox_style", None)
        group = PLANS.get((rows, neox))
        if (group and positions.shape == (3, rows) and positions.is_cuda
                and rotary.head_size == rotary.rotary_dim == 64
                and getattr(rotary, "mrope_interleaved", False)
                and tuple(rotary.mrope_section) == (12, 10, 10)
                and self.qk_nope_head_dim == 192 and q.shape == (rows, 32, 256)
                and q.is_contiguous() and k_pe.shape == (rows, 1, 64)
                and k_pe.stride()[-1] == 1 and q.dtype == k_pe.dtype == torch.bfloat16):
            from ...strided_rotary import rotate
            cache = rotary._match_cos_sin_cache_dtype(q)
            assert cache.ndim == 2 and cache.shape[1] == 64 and cache.is_contiguous()
            key = (rows, neox, cache.dtype)
            checked = getattr(self, "_strided_rope_checked", ())
            if key in checked:
                rotate(q[:, :, 192:], k_pe, positions, cache, neox, group)
            elif not torch.cuda.is_current_stream_capturing():
                qr, kr = self.rotary_emb(positions, q[:, :, 192:].clone(), k_pe.clone())
                rotate(q[:, :, 192:], k_pe, positions, cache, neox, group)
                if not (qr.equal(q[:, :, 192:]) and kr.equal(k_pe)):
                    raise RuntimeError("HY4 strided M-RoPE mismatch")
                self._strided_rope_checked = (*checked, key)
                from vllm.logger import init_logger
                init_logger("vllm.hy4.rotary").info_once(f"HY4 strided M-RoPE verified {key}")
            else:
                q[:, :, 192:], k_pe = self.rotary_emb(positions, q[:, :, 192:], k_pe)
        else:
            q[..., self.qk_nope_head_dim :], k_pe = self.rotary_emb(
                positions, q[..., self.qk_nope_head_dim :], k_pe
            )'''.replace('PLANS',repr(plans))
assert s.count(old)==1
s=s.replace(old,new)
compile(s,str(p),'exec')
p.write_text(s)
