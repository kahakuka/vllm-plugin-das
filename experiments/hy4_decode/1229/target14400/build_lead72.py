"""Launch the faster validated 36-row shared branch alongside the FP32 router."""
from pathlib import Path
import json
import shutil

prefix='verified 16 ranks, 77 layers, serial/front/up ms '
line,=(s for s in Path('logs/route_lead.log').read_text().splitlines() if s.startswith(prefix))
(serial,front,up),=json.loads(line[len(prefix):])
assert min(front,up)<serial*.98
up_only=up<front
root=Path('lead72')
shutil.copytree('shard72',root,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))

def change(rel,old,new):
    p=root/'vllm'/rel
    assert not p.is_symlink() and p.resolve().is_relative_to(root.resolve())
    s=p.read_text()
    assert s.count(old)==1
    s=s.replace(old,new)
    compile(s,str(p),'exec')
    p.write_text(s)

moe='models/hy_v4/nvidia/moe.py'
shared='model_executor/layers/fused_moe/runner/shared_experts.py'
kernel='model_executor/layers/fused_moe/modular_kernel.py'
tag='        router_logits, _ = self.gate(hidden_states)'
change(moe,tag,'''        elif hidden_states.shape == (36, 6144):
            shared = self.experts.shared_experts
            if shared is not None and shared._split_checked and shared.check_hy4_gate(hidden_states):
                shared.launch_before_router(hidden_states)
'''+tag)
tag='    def start_hy4_gate(self, x):'
op='self._split_gate, _ = self._layer.gate_up_proj(x)' if up_only else 'self._split_gate = self._layer(x)'
change(shared,tag,f'''    def launch_before_router(self, x):
        if self._stream is None:
            return
        assert self._split_gate is None
        self._input_ready_event[0].record(current_stream())
        with torch.cuda.stream(self._stream):
            self._input_ready_event[0].wait(self._stream)
            {op}
            self._output_ready_event[0].record(self._stream)
        self._hy4_pending = True
        if torch.cuda.is_current_stream_capturing():
            logger.info_once("HY4 lead72 captured up_only={up_only}")

'''+tag)
tag='            self._output[self._output_idx], _ = self._layer.down_proj(self._layer.act_fn(gate))'
consume=tag if up_only else '            self._output[self._output_idx] = gate'
change(shared,tag,'''            if getattr(self, "_hy4_pending", False):
                self.wait()
                self._hy4_pending = False
                if not torch.cuda.is_current_stream_capturing():
                    gate.record_stream(current_stream())
    '''+consume+'''
            else:
    '''+tag)
tag='                    if split:\n                        shared_experts.start_hy4_gate(shared_input)'
change(kernel,tag,tag.replace('if split:', 'if split and shared_experts._split_gate is None:'))
print('lead72',serial,front,up,'up_only',up_only)
