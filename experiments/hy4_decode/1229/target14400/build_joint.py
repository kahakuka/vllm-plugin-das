"""Use preprojected index Q in the normal, unbroken HY4 sparse attention graph."""
from pathlib import Path
import shutil

root=Path('joint60')
shutil.copytree('proj60',root,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
shutil.copy2('joint_qb.py',root/'hcu_vllm_das/joint_qb.py')
def edit(rel,before,after):
    path=root/rel
    s=path.read_text()
    assert not path.is_symlink() and s.count(before)==1
    s=s.replace(before,after)
    compile(s,str(path),'exec')
    path.write_text(s)

edit('hcu_vllm_das/models/hy4_standard/attention.py',
     '            q = self.q_b_proj(q_in)[0]', '''            from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
            if (kv_c_normed is not None and self.indexer is not None
                    and self.is_sparse and not self.skip_topk
                    and BreakableCUDAGraphCapture.current() is None):
                from ...joint_qb import joined
                q, q_c = joined(self, q_in, q_c)
            else:
                q = self.q_b_proj(q_in)[0]''')
edit('vllm/models/hy_v4/nvidia/attention.py','        q, _ = self.wq_b(qr)',
     '''        if isinstance(qr, tuple):
            qr, q = qr
        else:
            q, _ = self.wq_b(qr)''')
