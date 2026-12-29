"""Apply verified text positions, peer21 receive and the exact 30-row gate to duo60."""
from pathlib import Path
import shutil

root = Path("lean60")
assert '(30, True)' in Path('logs/router_mm.log').read_text().split('exact 30 ')[1].splitlines()[0]
shutil.copytree('duo60', root, symlinks=True, ignore=shutil.ignore_patterns('__pycache__'))
for rel in ('hcu_vllm_das/peer6.py', 'hcu_vllm_das/models/hy4_standard/d576_model_state.py',
            'vllm/model_executor/layers/fused_moe/router/gate_linear.py', 'vllm/models/hy_v4/nvidia/moe.py'):
    path = root / rel
    assert not path.is_symlink() and path.resolve().is_relative_to(root.resolve())
    data = (Path('rapid72') / rel).read_text()
    if rel.endswith('/moe.py'):
        assert data.count('self.gate._hy4_rows = 36') == 1
        data = data.replace('self.gate._hy4_rows = 36', 'self.gate._hy4_rows = 30')
    compile(data, rel, 'exec')
    path.write_text(data)
