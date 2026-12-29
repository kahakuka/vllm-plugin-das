"""Overlap the HY4 indexer with Q up-projection and rotary work for 48-row graphs."""
import ast
import difflib
from pathlib import Path
import shutil
from types import SimpleNamespace

rel = 'hcu_vllm_das/models/hy4_standard/attention.py'
old = code = (Path('stack48') / rel).read_text()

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
                    and hidden_states.shape[0] == 48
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
                if not getattr(self, "_idx_verified", False) and not torch.cuda.is_current_stream_capturing():
                    buf = self.indexer.topk_indices_buffer[:48]
                    concurrent = buf.clone()
                    self.indexer(hidden_states, q_c, positions, self.indexer_rope_emb)
                    if not buf.equal(concurrent):
                        raise RuntimeError("K5 concurrent top-k mismatch")
                    self._idx_verified = True
                    print("HY4 K5 index overlap verified", flush=True)
                from vllm.logger import init_logger
                init_logger("vllm.hy4.index").info_once("HY4 index overlap 48 active")
            elif self.indexer is not None and self.is_sparse and not self.skip_topk:''')
assert code.count('init_logger(__name__)') == 2
code = code.replace('init_logger(__name__)', 'init_logger("vllm.hy4.gate")')
replace('                        attn_out = gate(attn_out, gate_score)', '''                        if attn_out.shape[0] == 48:
                            from vllm.logger import init_logger
                            init_logger("vllm.hy4.gate").info_once(
                                f"HY4 K5 gate48 fallback {attn_out.shape} {attn_out.dtype} {attn_out.stride()} "
                                f"{gate_score.shape} {gate_score.dtype} {gate_score.stride()} "
                                f"parallel={self.o_proj.input_is_parallel} "
                                f"witness={bool(getattr(self.o_proj, '_hcu_lightop_int8_witness', None))} "
                                f"key={get_input_quant_key(self.o_proj)}")
                        attn_out = gate(attn_out, gate_score)''')
compile(code, rel, 'exec')

# Exercise the actual modified method with stream and operator spies.
method = next(f for f in ast.walk(ast.parse(code)) if isinstance(f, ast.FunctionDef) and f.name == '_joint_gate')
for node in ast.walk(method):
    if hasattr(node, "orelse"):
        node.orelse = [n for n in node.orelse if not isinstance(n, ast.ImportFrom)]
    if hasattr(node, 'body') and isinstance(node.body, list):
        node.body = [n for n in node.body if not isinstance(n, ast.ImportFrom)]
body = ast.unparse(method)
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
        (48,aux,False,None,'aux<-main enter index exit query rotary main<-aux ready attention out'),
        (40,aux,False,None,'query rotary index ready attention out'),
        (48,main,False,None,'query rotary index ready attention out'),
        (48,None,False,None,'query rotary index ready attention out'),
        (48,aux,True,None,'query rotary ready attention out'),
        (48,aux,False,True,'query rotary break out')]:
    events = []
    x.shape = (rows,6148)
    fake = SimpleNamespace(_idx_verified=True, _index_stream=stream, is_sparse=True, skip_topk=skip,
        indexer=op('index'), indexer_rope_emb=None, q_lora_rank=2048, kv_lora_rank=512,
        qk_rope_head_dim=64, qk_nope_head_dim=128, num_local_heads=32, qk_head_dim=192,
        v_head_dim=256, fused_qkv_a_proj=x, q_a_layernorm=lambda q:q, q_b_proj=op('query'),
        kv_a_layernorm=lambda k:k, rotary_emb=op('rotary'), mla_attn=x, gated_mla=False,
        _indexer_and_attn=op('break'), o_proj=op('out'))
    assert _joint_gate(fake, None, x) is x and events == expect.split(), events
root = Path('idx48')
shutil.copytree('stack48', root, symlinks=True, ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
(root/rel).write_text(code)
Path('idx48.patch').write_text(''.join(difflib.unified_diff(old.splitlines(True),code.splitlines(True),'a/'+rel,'b/'+rel,n=0)))
print('index overlap stream order and fallback checks passed')

