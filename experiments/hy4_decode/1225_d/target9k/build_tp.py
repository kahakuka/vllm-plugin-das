from pathlib import Path
import shutil,subprocess
root=Path('tp2')
if not root.exists():
    shutil.copytree('row16',root,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
def edit(name,*replacements):
    f=root/name
    s=(Path('row16')/name).read_text()
    for a,b in replacements:
        assert a in s,(name,a)
        s=s.replace(a,b)
    compile(s,name,'exec')
    f.write_text(s)
base='hcu_vllm_das/'
std=base+'models/hy4_standard/'
edit(std+'decode_graph.py',('"tensor_parallel_size": 1','"tensor_parallel_size": 2'),('"data_parallel_size": 16','"data_parallel_size": 8'),('data_parallel_rank < 16','data_parallel_rank < 8'))
edit(std+'pd_policy.py',('"tensor_parallel_size": 1,','"tensor_parallel_size": 1 if producer else 2,'),('1 if producer else 16','1 if producer else 8'))
edit(base+'models/hy_v4_flash/dfly_topology.py',('dp != 16','dp != 8'),('parallel.tensor_parallel_size != 1','parallel.tensor_parallel_size != 2'),('dp_size != 16','dp_size != 8'),('TP1/DP16','TP2/DP8'))
edit(base+'hy4_fused_routing.py',('(1,1,1,1,16)','(2,1,1,1,8)'),('(1,16,1,16)','(1,8,1,16)'),('DP16','TP2/DP8'))
edit(base+'hy4_ll_experts.py',('(1, 16, 1, 16)','(1, 8, 1, 16)'),('(1, 1, 1, 1, 16)','(2, 1, 1, 1, 8)'))
edit('vllm/models/hy_v4/nvidia/moe.py',
('from vllm.logger import', '''from vllm.distributed import tensor_model_parallel_all_gather
from vllm.model_executor.models.utils import sequence_parallel_chunk
from vllm.logger import'''),
('prefix=f"{prefix}.gate_up_proj",','prefix=f"{prefix}.gate_up_proj", disable_tp=not reduce_results,'),
('prefix=f"{prefix}.down_proj",','prefix=f"{prefix}.down_proj", disable_tp=not reduce_results,'),
('num_experts=self.n_routed_experts,','num_experts=self.n_routed_experts, is_sequence_parallel=True,'),
('router_logits, _ = self.gate(hidden_states)','hidden_states = sequence_parallel_chunk(hidden_states)\n        router_logits, _ = self.gate(hidden_states)'),
('return final_hidden_states.view(orig_shape)','return tensor_model_parallel_all_gather(final_hidden_states, 0)[:orig_shape[0]].view(orig_shape)'))
edit('vllm/v1/attention/backends/mla/flashmla_sparse.py',('self.prefill_padding = 64','self.prefill_padding = 32 if num_heads == 32 and kv_cache_dtype in ("auto","bfloat16") else 64'))
edit(base+'hy4_d576.py',('(64, 576)','(32, 576)'),(', 64, 512)',', 32, 512)'),('q.shape[0]<=16','q.shape[0]<=12'))
edit(base+'block_mla.py',('h=tl.arange(0,64)','h=tl.arange(0,32)'),('p*64+h','p*32+h'),('p*32768','p*16384'),('parts,64','parts,32'),('rows,64','rows,32'))
edit(base+'split_mla.py',('* 64 + head','* 32 + head'))
