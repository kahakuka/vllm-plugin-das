"""Install the tested post-load hook even on platforms without BF16x3."""
from pathlib import Path
import sys
for name in sys.argv[1:]:
    assert name in ('jointmm72','ahead72','vocab72')
    f=Path(name)/'vllm/models/hy_v4/nvidia/moe.py'
    s=f.read_text()
    tag='        self.gate._hy4_rows = 36'
    assert s.count(tag)==1 and '_GateLinearMethod' not in s and not f.is_symlink()
    s=s.replace(tag,'''        from vllm.model_executor.layers.fused_moe.router.gate_linear import (
            _GateLinearMethod, UnquantizedLinearMethod,
        )
        if type(self.gate.quant_method) is UnquantizedLinearMethod:
            self.gate.quant_method = _GateLinearMethod()
        if not isinstance(self.gate.quant_method, _GateLinearMethod):
            raise RuntimeError("Expected an unquantized HY4 gate")
'''+tag)
    compile(s,str(f),'exec')
    tmp=f.with_suffix('.tmp')
    tmp.write_text(s)
    tmp.replace(f)
