"""Fuse TP2 all-gather and input quantization on layers reusing indexer results."""
from pathlib import Path
import sys,shutil
from statistics import median
src,dst=sys.argv[1:]
assert src in ('focus60','focus66','prefetch60','return60','direct60','direct66','direct72') and Path(dst).name==dst
times={}
log='logs/quant_wall.log' if src.startswith('direct') else 'logs/probe_tp_quant.log'
for line in Path(log).read_text().splitlines():
    if line.startswith('exact '):
        _,gpu,m,a,b=line.split()
        times[int(gpu),int(m)]=float(a),float(b)
assert len(times)==40
for m in (24,27,30,33,36):
    old,new=zip(*(times[g,m] for g in range(0,16,2)))
    assert median(old)-median(new)>2
shutil.copytree(src,dst,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
pkg=Path(dst)/'hcu_vllm_das'
shutil.copyfile('tp_quant.py',pkg/'tp_quant.py')
def edit(p,*changes):
    assert not p.is_symlink()
    s=p.read_text()
    for a,b in changes:
        assert s.count(a)==1,(p,a)
        s=s.replace(a,b)
    compile(s,str(p),'exec')
    p.write_text(s)
edit(pkg/'join_proj.py',
    ('def project(layer,x):','def project(layer,x,quant_pair=None):'),
    ('        return a(x)[0],None','        assert quant_pair is None\n        return a(x)[0],None'),
    ('    if first:\n        assert not','    if first:\n        assert quant_pair is None\n        assert not'),
    ('q,s=per_token_quant_int8(x.contiguous())','q,s=per_token_quant_int8(x.contiguous()) if quant_pair is None else quant_pair'))
edit(pkg/'models/hy4_standard/attention.py',
    ('    def forward(self, positions, hidden_states, llama_4_scaling=None):','''    def quantize_tp_shard(self, x, rows):
        if (not self.skip_topk or not hasattr(self, "_joined_qkv")
                or not self.gated_mla or self.use_hpc_gated_mla
                or rows not in (48,54,60,66,72) or x.shape != (rows//2,6144)
                or x.dtype != torch.bfloat16 or not x.is_contiguous()):
            return None
        from vllm.distributed import get_tp_group
        tp = get_tp_group()
        if tp.world_size != 2:
            return None
        verified = getattr(self, "_tp_quant_verified", ())
        if rows not in verified and torch.cuda.is_current_stream_capturing():
            return None
        if not hasattr(tp, "_hy4_quant_group"):
            from ...tp_quant import PeerGroup
            tp._hy4_quant_group = PeerGroup(tp.cpu_group)
        pair = tp._hy4_quant_group.exchange(x)
        if rows not in verified:
            from vllm.distributed import tensor_model_parallel_all_gather
            from lightop.quant import per_token_quant_int8
            from vllm.logger import init_logger
            full = tensor_model_parallel_all_gather(x, 0)
            ref = per_token_quant_int8(full.contiguous())
            if not all(a.equal(b) for a,b in zip(pair,ref)):
                raise RuntimeError(f"HY4 TP2 quant mismatch {rows}")
            self._tp_quant_verified = (*verified, rows)
            init_logger("vllm.hy4.tp").info_once(f"HY4 TP2 quant verified {rows}")
        return pair

    def forward(self, positions, hidden_states, llama_4_scaling=None, quant_pair=None):'''),
    ('self._joint_gate(positions, hidden_states, llama_4_scaling)','self._joint_gate(positions, hidden_states, llama_4_scaling, quant_pair)'),
    ('        llama_4_scaling: torch.Tensor | None = None,\n    ) -> torch.Tensor:\n        gate_score',
     '        llama_4_scaling: torch.Tensor | None = None,\n        quant_pair=None,\n    ) -> torch.Tensor:\n        gate_score'),
    ('project(self, hidden_states)','project(self, hidden_states, quant_pair)'),
    ('output_shape = (\n            hidden_states.shape[0],','output_shape = (\n            q.shape[0],'))
edit(Path(dst)/'vllm/models/hy_v4/amd/model.py',
    ('''        if getattr(self, "sp_in", False):
            hidden_states = tensor_model_parallel_all_gather(hidden_states, 0)[:positions.shape[-1]]
        attention_output = self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
        )''','''        quant_pair = None
        if getattr(self, "sp_in", False):
            if hasattr(self.self_attn, "quantize_tp_shard"):
                quant_pair = self.self_attn.quantize_tp_shard(hidden_states, positions.shape[-1])
            if quant_pair is None:
                hidden_states = tensor_model_parallel_all_gather(hidden_states, 0)[:positions.shape[-1]]
        if quant_pair is None:
            attention_output = self.self_attn(positions=positions, hidden_states=hidden_states)
        else:
            attention_output = self.self_attn(
                positions=positions, hidden_states=hidden_states, quant_pair=quant_pair
            )'''))
