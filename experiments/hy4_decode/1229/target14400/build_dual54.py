"""Overlap the read-only Q-B projection with the lightning indexer."""
from pathlib import Path
from difflib import unified_diff
import shutil

root=Path('dual54')
shutil.copytree('forward54',root,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
rel='hcu_vllm_das/models/hy4_standard/attention.py'
p=root/rel
assert not p.is_symlink()
old=p.read_text()
new=old.replace('        gate_score = None','''        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
        indexed = False
        gate_score = None''')
proj='            q = self.q_b_proj(q_in)[0]'
branch='''            if (rows in (48, 54, 60, 66, 72) and kv_c_normed is not None
                    and self.indexer is not None and self.is_sparse and not self.skip_topk
                    and BreakableCUDAGraphCapture.current() is None):
                from vllm.utils.torch_utils import aux_stream
                from vllm.logger import init_logger
                side = aux_stream()
                main = torch.cuda.current_stream()
                capturing = torch.cuda.is_current_stream_capturing()
                check = not capturing and getattr(self, "_overlap_checked", 0) != rows
                if check:
                    baseline = self.q_b_proj(q_in)[0]
                side.wait_stream(main)
                with torch.cuda.stream(side):
                    q = self.q_b_proj(q_in)[0]
                self.indexer(hidden_states, q_c, positions, self.indexer_rope_emb)
                main.wait_stream(side)
                if not capturing:
                    q.record_stream(main)
                if check:
                    if not q.equal(baseline):
                        raise RuntimeError("HY4 Q projection overlap mismatch")
                    self._overlap_checked = rows
                    init_logger("vllm.hy4.dual").info_once(f"HY4 dual verified {rows}")
                indexed = True
            else:
                q = self.q_b_proj(q_in)[0]'''
assert old.count(proj)==1 and new.count('indexed = False')==1
new=new.replace(proj,branch).replace('        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture\n        if BreakableCUDAGraphCapture.current() is None:', '        if BreakableCUDAGraphCapture.current() is None:')
new=new.replace('if self.indexer is not None and self.is_sparse and not self.skip_topk:', 'if not indexed and self.indexer is not None and self.is_sparse and not self.skip_topk:')
assert new.count('if not indexed')==1
compile(new,str(p),'exec')
p.write_text(new)
Path('dual54.patch').write_text(''.join(unified_diff(
    old.splitlines(True),new.splitlines(True),'a/'+rel,'b/'+rel,n=0)))
