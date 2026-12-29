"""Launch the checked shared expert before the HY4 router in sharded decode."""
import json
from pathlib import Path
import shutil
import sys

size=int(sys.argv[1])
assert size in (60,66,72)
prefix='verified 16 ranks, 231 layers, serial/front/early ms '
line,=(x for x in Path('logs/route_front.log').read_text().splitlines() if x.startswith(prefix))
serial,front,early=json.loads(line[len(prefix):])[(size-60)//6]
assert front<min(serial,early)*.98
dst=Path(f'front{size}')
shutil.copytree(f'mix{size}', dst,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
p=dst/'vllm/models/hy_v4/nvidia/moe.py'
assert not p.is_symlink()
s=p.read_text()
anchor='        router_logits, _ = self.gate(hidden_states)'
assert s.count(anchor)==1
s=s.replace(anchor,f'''        elif hidden_states.shape == ({size//2}, 6144):
            shared = self.experts.shared_experts
            if shared is not None and shared._split_checked and shared.check_hy4_gate(hidden_states):
                if shared.start_hy4_aux(hidden_states) and torch.cuda.is_current_stream_capturing():
                    logger.info_once("HY4 shared expert captured before router")
'''+anchor)
assert 'import torch' in s
compile(s,str(p),'exec')
p.write_text(s)
p=dst/'vllm/model_executor/layers/fused_moe/modular_kernel.py'
assert not p.is_symlink()
s=p.read_text()
anchor='if split and shared_experts.start_hy4_aux(shared_input):'
assert s.count(anchor)==1
s=s.replace(anchor,'''if split and (shared_experts._split_gate is not None
                          or shared_experts.start_hy4_aux(shared_input)):''')
compile(s,str(p),'exec')
p.write_text(s)
print(dst,serial,front,early)
