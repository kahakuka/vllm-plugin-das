"""Build an isolated copy with gate projection overlapping QKV projection."""
import difflib,pathlib,shutil,sysconfig
from pathlib import Path
src=Path(sysconfig.get_paths()['purelib'])/'vllm/models/hy_v4/nvidia/attention.py'
stock=src.read_text()
body=stock[stock.rindex("    def forward(",0,stock.index('        q_c = None')):]
body=body[:body.index('        return out\n')+len('        return out\n')]
assert 'qkv_lora' in body and 'self.linear_gate(hidden_states)' in body
body=body.replace('    def forward(', '    def _parallel_gate(')
body=body.replace('                gate_score = self.linear_gate(hidden_states)[0]','                assert gate_score is not None')
body=body.replace('        q_c = None','''        stream = _gate_stream(hidden_states.device)
        main = torch.cuda.current_stream(hidden_states.device)
        stream.wait_stream(main)
        with torch.cuda.stream(stream):
            gate_score = self.linear_gate(hidden_states)[0]
        q_c = None''')
body=body.replace('        self._indexer_and_attn(','''        main.wait_stream(stream)
        gate_score.record_stream(main)
        self._indexer_and_attn(''')
root=Path('gate')
shutil.copytree('split',root,ignore=shutil.ignore_patterns('__pycache__'))
rel='hcu_vllm_das/models/hy4_standard/attention.py'
p=root/rel
orig=s=p.read_text()
s=s.replace('import ast','''import torch
from functools import cache

@cache
def _gate_stream(device):
    from vllm.logger import init_logger
    init_logger("vllm.hy4.overlap").info_once("HY4 decode parallel gate projection active")
    return torch.cuda.Stream(device=device)

import ast''')
s=s.replace('        output = super().forward(positions, hidden_states, llama_4_scaling)','''        if self.gated_mla and not self.use_hpc_gated_mla and self.linear_gate is not None:
            output = self._parallel_gate(positions, hidden_states, llama_4_scaling)
        else:
            output = super().forward(positions, hidden_states, llama_4_scaling)''')
s+='\n'+body.replace('hpc_gated_mla_gemm(', 'native.hpc_gated_mla_gemm(')
compile(s,str(p),'exec')
p.write_text(s)
Path('gate.patch').write_text(''.join(difflib.unified_diff(orig.splitlines(True),s.splitlines(True),'a/'+rel,'b/'+rel)))
