"""Specialize the verified TP2/DP8 path for 12 requests per rank."""
from pathlib import Path
import difflib

diff=[]
def change(name,*pairs):
    before=(Path('agmask48')/name).read_text()
    src=before
    for a,b in pairs:
        assert a in src,a
        src=src.replace(a,b)
    (Path('wide72')/name).write_text(src)
    diff.extend(difflib.unified_diff(before.splitlines(True),src.splitlines(True),'a/'+name,'b/'+name,n=0))

change('hcu_vllm_das/hy4_d576.py',('topk_length.numel() == 48','topk_length.numel() == q.shape[0]'),('q.shape[0] == 48','q.shape[0] in (48, 72)'),('mask48 active','mask active'))
change('hcu_vllm_das/block_mla.py',('rows==48','rows in (48,72)'))
change('hcu_vllm_das/mqa_group.py',('b in (4, 3, 5)','b in (3, 4, 5, 6)'))
change('vllm/distributed/device_communicators/cuda_communicator.py',
       ('== (24, 6144)','in ((24, 6144), (36, 6144))'),('== (24, 2048)','in ((24, 2048), (36, 2048))'),
       ('== (48, 6144)','in ((48, 6144), (72, 6144))'),
       ('new_empty((24, 6144))','new_empty((input_.shape[0] // 2, 6144))'))
change('vllm/model_executor/layers/fused_moe/runner/shared_experts.py',
       ('x.shape != (24, 6144)','x.shape not in ((24, 6144), (36, 6144))'))
change('vllm/model_executor/layers/fused_moe/modular_kernel.py',
       ('shared_experts_input.shape == (24, 6144)','shared_experts_input.shape in ((24, 6144), (36, 6144))'))
Path('wide72.patch').write_text(''.join(diff))
