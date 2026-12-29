"""Join all EP ranks after JIT and before the first mixed model warmup."""
import shutil
import sys
from pathlib import Path

src,name=sys.argv[1:]
assert src in ('peer60','early60') and Path(name).name==name
root=Path(name)
shutil.copytree(src,root,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
p=root/'vllm/v1/worker/gpu_worker.py'
assert not p.is_symlink()
s=p.read_text()
line='        kernel_warmup(self)\n'
assert s.count(line)==1
s=s.replace(line,line+'''
        if self.use_v2_model_runner and self.vllm_config.parallel_config.enable_expert_parallel:
            from vllm.distributed.parallel_state import get_ep_group

            torch.accelerator.synchronize()
            get_ep_group().barrier()
            logger.info_once("HY4 EP warmup joined")
''')
compile(s,str(p),'exec')
p.write_text(s)
