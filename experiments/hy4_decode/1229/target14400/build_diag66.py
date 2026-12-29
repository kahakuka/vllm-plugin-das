"""Measure the component costs for the joined 11-request decode graph only."""
from pathlib import Path
import shutil
import subprocess

root=Path('diag66')
shutil.copytree('join66',root,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
with open('profile72.patch') as src:
    subprocess.run(['patch','-d',str(root),'-p1'],stdin=src,check=True)
def edit(rel,*edits):
    path=root/rel
    assert not path.is_symlink()
    s=path.read_text()
    for a,b in edits:
        assert s.count(a)==1,a
        s=s.replace(a,b)
    compile(s,rel,'exec')
    path.write_text(s)

pkg='hcu_vllm_das/'
edit(pkg+'stamp.py',
     ('global buf,cursor,rank,loads','global buf,cursor,rank,loads,detail'),
     ('    cursor=torch.zeros','    detail=torch.zeros_like(buf)\n    cursor=torch.zeros'),
     ("np.save(Path('logs/profile72')/f'stages44_", """np.save(Path('logs/detail66')/f'detail_{rank:02d}_{steps:05d}.npy',detail.cpu().numpy())
        np.save(Path('logs/detail66')/f'stages44_"""),
     ("Path('logs/profile72')","Path('logs/detail66')"),
     ('def hook(i,slot):','''def sub(slot):
    if buf is not None and layer<78:
        tick[(1,)](detail,cursor,layer*16+slot,False,num_warps=1)

def hook(i,slot):'''))
edit(pkg+'models/hy4_standard/attention.py',
     ('            qkv_lora, gate_score = project(self, hidden_states)','''            from ...stamp import sub
            qkv_lora, gate_score = project(self, hidden_states)
            sub(0)'''),
     ('            q = self.q_b_proj(q_in)[0]','''            sub(1)
            q = self.q_b_proj(q_in)[0]
            sub(2)'''))
edit('vllm/model_executor/layers/sparse_attn_indexer.py',
     ('            logits = fp8_fp4_paged_mqa_logits(','''            from hcu_vllm_das.stamp import sub
            sub(3)
            logits = fp8_fp4_paged_mqa_logits('''),
     ('        get_indexer_topk(topk_backend)(','''        from hcu_vllm_das.stamp import sub
        sub(4)
        get_indexer_topk(topk_backend)('''),
     ('            gathered = tensor_model_parallel_all_gather(topk_indices, 0)','''            sub(5)
            gathered = tensor_model_parallel_all_gather(topk_indices, 0)
            sub(6)'''))
edit(pkg+'block_mla.py',
     ('    _partial[','    from .stamp import sub\n    sub(7)\n    _partial['),
     ('    _merge2[','    sub(8)\n    _merge2['),
     ('    return out,om,ol','    sub(9)\n    return out,om,ol'))
Path('logs/detail66').mkdir()
