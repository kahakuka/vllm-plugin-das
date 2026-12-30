"""Use the same per-layer logical-to-physical map in the EP16 dispatch kernel."""
from pathlib import Path
import shutil
root=Path('slots72')
shutil.copytree('sum72',root,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
p=root/'hcu_vllm_das/peer6.py'
assert not p.is_symlink()
s=p.read_text()
s=s.replace('libpeer35.so','libpeer36.so').replace('lib.scatter.argtypes=[P,I,I]+[P]*4','lib.scatter.argtypes=[P,I,I]+[P]*5')
assert s.split('    def dispatch(')[1] == Path('peer35.py').read_text().split('    def dispatch(')[1]
p.write_text(s.split('    def dispatch(')[0]+'    def dispatch('+Path('peer36.py').read_text().split('    def dispatch(')[1])
p=root/'vllm/model_executor/layers/fused_moe/runner/moe_runner.py'
assert not p.is_symlink()
s=p.read_text()
mark='            topk_weights, topk_ids = self.router.select_experts('
assert s.count(mark)==1
s=s.replace(mark,'''            if hasattr(self.router, "_hy4_slots"):
                prepare = self._quant_method.moe_kernel.prepare_finalize
                peer = getattr(prepare, "hy4_peer", None)
                if peer is not None and peer.active:
                    assert prepare.global_to_physical is None
                    prepare._hy4_slots = self.router._hy4_slots
                    self.router._hy4_dispatch_slots = True
                else:
                    self.router._hy4_dispatch_slots = False
'''+mark)
p.write_text(s)
p=root/'hcu_vllm_das/hy4_fused_routing.py'
assert not p.is_symlink()
s=p.read_text()
mark='    return weights, self._hy4_slots[ids].to(ids.dtype)'
assert s.count(mark)==1
p.write_text(s.replace(mark,'''    if getattr(self, "_hy4_dispatch_slots", False):
        return weights, ids
'''+mark))
p=root/'hcu_vllm_das/moe/ct_w4a8_prepare.py'
assert not p.is_symlink()
s=p.read_text()
mark='                a1.contiguous(), ids.long().contiguous(), self.max_tokens_per_rank)'
assert s.count(mark)==1
s=s.replace(mark,'''                a1.contiguous(), ids.long().contiguous(), self.max_tokens_per_rank,
                self._hy4_slots)''')
mark='            received, counts, handle, hook = self.hy4_peer.dispatch('
s=s.replace(mark,'''            if not getattr(self, "_slot_reported", False) and ids.shape[0] == 36:
                print("HY4 EP16 fused slot map active", ids.dtype, flush=True)
                self._slot_reported = True
'''+mark)
p.write_text(s)
