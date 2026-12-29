"""Allow full hidden + INT8 TP2 exchange on 72-row indexed projections."""
from pathlib import Path
from statistics import median
import shutil

proof=[s.split() for s in Path('logs/probe_index_tp72.log').read_text().splitlines() if s.startswith('exact ')]
assert len(proof)==40 and {(int(x[1]),int(x[2])) for x in proof}=={(g,m) for g in range(0,16,2) for m in (24,27,30,33,36)}
base,trial=(median(float(x[j]) for x in proof if x[2]=='36') for j in (3,4))
print('RCCL + quant / combined microseconds',base,trial)
assert trial<base*.98
root=Path('link72')
shutil.copytree('return72',root,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
shutil.copyfile('tp_index.py',root/'hcu_vllm_das/tp_index.py')
p=root/'hcu_vllm_das/models/hy4_standard/attention.py'
s=p.read_text()
assert not p.is_symlink()
s=s.replace('if (not self.skip_topk or not hasattr(self, "_joined_qkv")','if ((not self.skip_topk and rows != 72) or not hasattr(self, "_joined_qkv")')
tag='        if not hasattr(tp, "_hy4_quant_group"):'
assert s.count(tag)==1
s=s.replace(tag,'''        if not self.skip_topk:
            if not hasattr(tp, "_hy4_index_group"):
                from ...tp_index import PeerGroup
                tp._hy4_index_group = PeerGroup(tp.cpu_group)
            full, data, scales = tp._hy4_index_group.exchange(x)
            if rows not in verified:
                from vllm.distributed import tensor_model_parallel_all_gather
                from lightop.quant import per_token_quant_int8
                from vllm.logger import init_logger
                ref = tensor_model_parallel_all_gather(x, 0)
                q, scale = per_token_quant_int8(ref.contiguous())
                if not (full.equal(ref) and data.equal(q) and scales.equal(scale)):
                    raise RuntimeError("HY4 index projection mismatch")
                self._tp_quant_verified = (*verified, rows)
                init_logger("vllm.hy4.tp").info_once(f"HY4 TP2 index verified {rows}")
            return full, data, scales
'''+tag)
compile(s,str(p),'exec')
p.write_text(s)
p=root/'vllm/models/hy_v4/amd/model.py'
tag='                quant_pair = self.self_attn.quantize_tp_shard(hidden_states, positions.shape[-1])'
s=p.read_text()
assert s.count(tag)==1 and not p.is_symlink()
s=s.replace(tag,tag+'''
                if quant_pair is not None and len(quant_pair) == 3:
                    hidden_states, data, scales = quant_pair
                    quant_pair = (data, scales)''')
compile(s,str(p),'exec')
p.write_text(s)
