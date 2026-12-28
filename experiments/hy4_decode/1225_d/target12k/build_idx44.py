"""Overlap the HY4 indexer with Q up-projection and rotary work for 44-row graphs."""
import ast
import difflib
from pathlib import Path
import shutil
import textwrap
from types import SimpleNamespace

rel = 'hcu_vllm_das/models/hy4_standard/attention.py'
old = code = (Path('qlm') / rel).read_text()

def replace(anchor, body):
    global code
    assert code.count(anchor) == 1
    code = code.replace(anchor, body)

replace('        self._topk_snapshot = None', '''        self._topk_snapshot = None
        from vllm.utils.torch_utils import aux_stream
        self._index_stream = aux_stream() if self.indexer is not None else None''')
replace('        gate_score = None', '''        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
        gate_score = None
        launched = False''')
replace('            q = self.q_b_proj(q_c)[0]', '''            stream = self._index_stream
            if (stream is not None and self.is_sparse and not self.skip_topk
                    and hidden_states.shape[0] == 44
                    and BreakableCUDAGraphCapture.current() is None):
                main = torch.cuda.current_stream()
                if stream != main:
                    stream.wait_stream(main)
                    with torch.cuda.stream(stream):
                        self.indexer(hidden_states, q_c, positions, self.indexer_rope_emb)
                    launched = True
            q = self.q_b_proj(q_c)[0]''')
replace('''        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
        if BreakableCUDAGraphCapture.current() is None:
            if self.indexer is not None and self.is_sparse and not self.skip_topk:''',
'''        if BreakableCUDAGraphCapture.current() is None:
            if launched:
                # Inputs belong to main. Top-k and the draft snapshot are persistent.
                main.wait_stream(stream)
                from vllm.logger import init_logger
                init_logger("vllm.hy4.index").info_once("HY4 index overlap 44 active")
            elif self.indexer is not None and self.is_sparse and not self.skip_topk:''')
compile(code, rel, 'exec')

# Exercise the actual modified method with stream and operator spies.
method = next(f for f in ast.walk(ast.parse(code)) if isinstance(f, ast.FunctionDef) and f.name == '_joint_gate')
body = textwrap.dedent(ast.get_source_segment(code, method, padded=True))
body = '\n'.join(line for line in body.splitlines() if 'from vllm.' not in line and 'from ...join_proj' not in line)
exec('from __future__ import annotations\n' + body)
class Stream:
    def __init__(self, name):
        self.name = name
    def wait_stream(self, other):
        events.append(self.name + '<-' + other.name)
    def __enter__(self):
        events.append('enter')
    def __exit__(self, *args):
        events.append('exit')
class Tensor:
    def split(self, *args, **kwargs):
        return self, self
    def view(self, *args):
        return self
    def unsqueeze(self, *args):
        return self
    def __getitem__(self, key):
        return self
    def __setitem__(self, key, val):
        pass
x = Tensor()
project = lambda layer, hidden:(x,None)
main, aux = Stream('main'), Stream('aux')
torch = SimpleNamespace(cuda=SimpleNamespace(current_stream=lambda:main,stream=lambda s:s),empty=lambda *a,**k:x)
BreakableCUDAGraphCapture = SimpleNamespace(current=lambda:brk)
init_logger = lambda name:SimpleNamespace(info_once=lambda s:None)
def op(name):
    def call(*args, **kwargs):
        events.append(name)
        return (x,x) if name in ('rotary','out') else x
    return call
x.impl = SimpleNamespace(record_logical_topk_ready=op('ready'))
Tensor.__call__ = lambda self,*a,**kw:op('attention')()
x.dtype, x.device = None, None
for rows, stream, skip, brk, expect in [
        (44,aux,False,None,'aux<-main enter index exit query rotary main<-aux ready attention out'),
        (40,aux,False,None,'query rotary index ready attention out'),
        (44,main,False,None,'query rotary index ready attention out'),
        (44,None,False,None,'query rotary index ready attention out'),
        (44,aux,True,None,'query rotary ready attention out'),
        (44,aux,False,True,'query rotary break out')]:
    events = []
    x.shape = (rows,6144)
    fake = SimpleNamespace(_index_stream=stream, is_sparse=True, skip_topk=skip,
        indexer=op('index'), indexer_rope_emb=None, q_lora_rank=2048, kv_lora_rank=512,
        qk_rope_head_dim=64, qk_nope_head_dim=128, num_local_heads=32, qk_head_dim=192,
        v_head_dim=256, fused_qkv_a_proj=x, q_a_layernorm=lambda q:q, q_b_proj=op('query'),
        kv_a_layernorm=lambda k:k, rotary_emb=op('rotary'), mla_attn=x, gated_mla=False,
        _indexer_and_attn=op('break'), o_proj=op('out'))
    assert _joint_gate(fake, None, x) is x and events == expect.split(), events
root = Path('idx44')
shutil.copytree('qlm', root, symlinks=True, ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
(root/rel).write_text(code)
Path('idx44.patch').write_text(''.join(difflib.unified_diff(old.splitlines(True),code.splitlines(True),'a/'+rel,'b/'+rel)))
print('index overlap stream order and fallback checks passed')

