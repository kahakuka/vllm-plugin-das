"""Only overlap validated shared-expert sizes that improve the EP16 graph."""
import json
from pathlib import Path
import shutil
import sys

src,dst=sys.argv[1:]
assert src in ('joint72','joint66','duo60','direct60','direct66','stable60','stable66') and Path(dst).name==dst
prefix='verified 16 ranks, 231 layers, serial/early/late ms '
line,=(x for x in Path('logs/route_side.log').read_text().splitlines() if x.startswith(prefix))
times=json.loads(line[len(prefix):])
size=int(src[-2:])
assert dst==f'side{size}'
serial,early,late=times[(size-60)//6]
assert min(early,late)<.98*serial, times
shutil.copytree(src,dst,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
pkg=Path(dst)/'vllm/model_executor/layers/fused_moe'
p=pkg/'runner/shared_experts.py'
assert not p.is_symlink()
s=p.read_text()
a=s.index('    def start_hy4_gate(')
s=s[:a]+f'''    def start_hy4_aux(self, x):
        if self._stream is None or x.shape != ({size//2}, 6144):
            return False
        assert self._split_gate is None
        self._input_ready_event[0].record(current_stream())
        with torch.cuda.stream(self._stream):
            self._input_ready_event[0].wait(self._stream)
            self._split_gate = self._layer(x)
            self._output_ready_event[0].record(self._stream)
        if torch.cuda.is_current_stream_capturing():
            logger.info_once("HY4 shared expert captured on auxiliary stream")
        return True

'''+s[a:]
anchor='            self._output[self._output_idx], _ = self._layer.down_proj(self._layer.act_fn(gate))'
assert s.count(anchor)==1
s=s.replace(anchor,f'''            if self._stream is not None and shared_experts_input.shape == ({size//2}, 6144):
                self.wait()
                self._output[self._output_idx] = gate
            else:
    '''+anchor)
compile(s,str(p),'exec')
p.write_text(s)
p=pkg/'modular_kernel.py'
assert not p.is_symlink()
s=p.read_text()
anchor='                     and shared_experts.check_hy4_gate(shared_input))'
assert s.count(anchor)==1
a=s.index(anchor)+len(anchor)
if late < early:
    a=s.index('            # TODO(lucas): refactor this in the alternative schedules followup',a)-1
s=s[:a]+'''
            if split and shared_experts.start_hy4_aux(shared_input):
                split = False'''+s[a:]
compile(s,str(p),'exec')
p.write_text(s)
print(src,dst,serial,early,late)
