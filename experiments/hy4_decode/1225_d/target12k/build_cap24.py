"""Right-size only the standard HY4 TP2 target LL buffer after SP splitting."""
import difflib
from pathlib import Path
import shutil
import copy
from types import SimpleNamespace as Obj

base = Path('qlm')
dest = Path('cap24')
model = (base/'hcu_vllm_das/models/hy4_standard/model.py').read_text()
forward = (base/'vllm/models/hy_v4/amd/model.py').read_text()
assert 'layer.mlp.sharded_input = True' in model
assert 'attention_output = tensor_model_parallel_reduce_scatter(attention_output, 0)' in forward
assert 'if a1.shape[0] > self.max_tokens_per_rank:' in (
    base/'hcu_vllm_das/moe/ct_w4a8_prepare.py').read_text()
runtime = Path('hcu_vllm_das/moe/ct_w4a8_runtime.py')
experts = Path('hcu_vllm_das/hy4_ll_experts.py')
gate = '''    if (backend == 'deepep_low_latency' and not shared_ipc and config is not None
            and moe.max_num_tokens == config.scheduler_config.max_num_batched_tokens == 44
            and getattr(config.model_config.hf_config, 'enable_ihc', False)
            and (moe.num_experts, moe.num_local_experts, moe.experts_per_token,
                 moe.hidden_dim, moe.moe_parallel_config.ep_size) == (256, 16, 8, 6144, 16)):
        from hcu_vllm_das.models.hy4_standard.decode_graph import enabled
        if enabled(config):
            # Each TP rank dispatches at most ceil(44 / 2) rows. Round up
            # to a multiple of 8 and retain the LL pre-dispatch bounds check.
            factory_moe = copy.copy(moe)
            factory_moe.max_num_tokens = 24
            _logger.info_once("HY4 TP2 SP target LL capacity 24")
'''
anchor = '    native=native_make_prepare_finalize('
a = (base/runtime).read_text()
b = (base/experts).read_text()
cond = 'and capacity == cfg.scheduler_config.max_num_batched_tokens'
shape = 'out.shape[:2] == (16, 704)'
assert a.count(anchor) == b.count(cond) == b.count(shape) == 1
new = a.replace(anchor,gate+anchor)
other = b.replace(cond,'''and (capacity == cfg.scheduler_config.max_num_batched_tokens
             or (capacity, cfg.scheduler_config.max_num_batched_tokens) == (24, 44))''')
other = other.replace(shape,'out.shape[:2] in ((16, 704), (16, 384))')

# Exercise the injected gate with an isolated manager and mocked graph policy.
exec('def factory(moe, config, backend, shared_ipc):\n    factory_moe = moe\n'
     + gate.replace('from hcu_vllm_das.models.hy4_standard.decode_graph import enabled',
                    'enabled = lambda cfg: cfg.graph') + '    return factory_moe\n')
_logger = Obj(info_once=lambda message: None)
for n in range(1,45):
    assert (n+1)//2 <= 24 and 16*((n+1)//2) <= 384
for n in (40,44,48):
    for shared in (True,False):
        for graph in (True,False):
            for ihc in (True,False):
                for experts_n in (128,256):
                    cfg = Obj(graph=graph, scheduler_config=Obj(max_num_batched_tokens=n),
                              model_config=Obj(hf_config=Obj(enable_ihc=ihc)))
                    moe = Obj(max_num_tokens=n,num_experts=experts_n,num_local_experts=16,
                              experts_per_token=8,hidden_dim=6144,moe_parallel_config=Obj(ep_size=16))
                    obj = factory(moe,cfg,'deepep_low_latency',shared)
                    target = n == 44 and not shared and graph and ihc and experts_n == 256
                    assert obj.max_num_tokens == (24 if target else n)
                    assert (obj is not moe) == target and moe.max_num_tokens == n
shutil.copytree(base,dest,symlinks=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
with open('cap24.patch','w') as f:
    for path, old, code in ((runtime,a,new),(experts,b,other)):
        compile(code,str(path),'exec')
        assert not (dest/path).is_symlink()
        (dest/path).write_text(code)
        f.writelines(difflib.unified_diff(old.splitlines(True),code.splitlines(True),
                                          'a/'+str(path),'b/'+str(path)))
print('verified 44 row bounds, 48 policy cases and both modified modules')
