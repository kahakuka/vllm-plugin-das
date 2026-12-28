import shutil,sys
from pathlib import Path
base,dst=map(Path,sys.argv[1:])
shutil.copytree(base,dst,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
def edit(name,old,new):
    f=dst/'hcu_vllm_das'/name
    s=f.read_text()
    assert s.count(old)==1
    s=s.replace(old,new)
    compile(s,name,'exec')
    f.write_text(s)
edit('moe/ct_w4a8_runtime.py','    native=native_make_prepare_finalize(moe=factory_moe,','''    # HY4 TP2: the MoE input is sequence-sharded before dispatch.
    if (backend == 'deepep_low_latency' and moe.moe_parallel_config.sp_size == 2
            and moe.moe_parallel_config.ep_size == 16 and moe.num_experts == 256
            and moe.max_num_tokens == 32 and not shared_ipc):
        factory_moe = copy.copy(moe)
        factory_moe.max_num_tokens = 16
    native=native_make_prepare_finalize(moe=factory_moe,''')
edit('hy4_ll_experts.py','and capacity == cfg.scheduler_config.max_num_batched_tokens','and capacity * actual.sp_size == cfg.scheduler_config.max_num_batched_tokens')
