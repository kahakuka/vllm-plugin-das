"""Use native transport throughout profiling and mixed warmup. Switch all EP ranks together."""
from pathlib import Path
import subprocess
import sys

src,name=sys.argv[1:]
subprocess.run(['python3','build_sync.py',src,name],check=True)
def replace(file,a,b):
    p=Path(name,file)
    s=p.read_text()
    assert s.count(a)==1 and not p.is_symlink()
    s=s.replace(a,b)
    compile(s,str(p),'exec')
    p.write_text(s)

replace('hcu_vllm_das/peer6.py','class PeerGroup:', 'class PeerGroup:\n    active = False')
for file in ('hcu_vllm_das/moe/ct_w4a8_prepare.py',
             'vllm/model_executor/layers/fused_moe/prepare_finalize/deepep_ll.py'):
    replace(file,"if hasattr(self, 'hy4_peer'):", "if hasattr(self, 'hy4_peer') and self.hy4_peer.active:")
replace('vllm/v1/worker/gpu_worker.py', '        cuda_graph_memory_bytes = 0', '''        if self.use_v2_model_runner and self.vllm_config.parallel_config.enable_expert_parallel:
            from hcu_vllm_das.peer6 import PeerGroup

            torch.accelerator.synchronize()
            get_ep_group().barrier()
            PeerGroup.active = True
            logger.info_once("HY4 EP IPC active after warmup")

        cuda_graph_memory_bytes = 0''')
