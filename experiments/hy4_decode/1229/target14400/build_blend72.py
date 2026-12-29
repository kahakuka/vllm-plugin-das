from pathlib import Path
import shutil

root = Path('blend72')
shutil.copytree('shard72',root,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
for f in ('hcu_vllm_das/peer6.py','hcu_vllm_das/tp_quant.py','hcu_vllm_das/tp_index.py','vllm/models/hy_v4/amd/model.py'):
    assert not (root/f).is_symlink()
    shutil.copyfile(Path('link72')/f,root/f)
f='hcu_vllm_das/models/hy4_standard/attention.py'
p=root/f
assert not p.is_symlink()
s=p.read_text()
t=(Path('link72')/f).read_text()
a='    def quantize_tp_shard'
b='    def forward('
s=s[:s.index(a)]+t[t.index(a):t.index(b,t.index(a))]+s[s.index(b,s.index(a)):]
assert 'HY4 TP2 index verified' in s and 'twin_qb' in s
p.write_text(s)
p=root/'hcu_vllm_das/hy4_ihc_launch.py'
assert not p.is_symlink()
s=p.read_text()
a='        if rows in (27, 30, 33):'
assert s.count(a)==1
p.write_text(s.replace(a,'''        if rows == 36:
            from .ihc_prefetch import triton_ihc_post_pre_rms_norm as prefetch
            logger.info_once("HY4 iHC prefetch active 36")
            return prefetch(x, *args, token_first=True, warps=4, stride=12,
                            group=2, preload=3, vector=False)
'''+a))
