"""Pretranspose only the exact FP32 HY4 router shape at weight load."""
import ast
from pathlib import Path
import shutil
import sys

size=int(sys.argv[1])
assert size in (60,72)
m=size//2
log=Path('logs/router_mm.log').read_text()
assert 'verified FP32 router over 24 inputs per size' in log
times,=(ast.literal_eval(l.split(' ',2)[2]) for l in log.splitlines() if l.startswith(f'exact {m} '))
assert times[m,True]<.96*times[m,False]
source=sys.argv[2] if len(sys.argv)>2 else 'front'
assert source in ('front','joint')
dst=Path(f'{source}mm{size}')
shutil.copytree(f'{source}{size}',dst,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))

def insert(p,anchor,code):
    s=p.read_text()
    assert not p.is_symlink() and s.count(anchor)==1
    s=s.replace(anchor,code+anchor)
    compile(s,str(p),'exec')
    tmp=p.with_suffix('.tmp')
    tmp.write_text(s)
    tmp.replace(p)

insert(dst/'vllm/models/hy_v4/nvidia/moe.py','        self.shared_experts: HYV4FeedForward | None',
       f'        self.gate._hy4_rows = {m}\n')
p=dst/'vllm/model_executor/layers/fused_moe/router/gate_linear.py'
insert(p,'        # Tier 1: cuteDSL ll_bf16_gemm', '''        wt = getattr(self, "_hy4_weight_t", None)
        if (wt is not None and x.shape == (self._hy4_rows, 6144)
                and x.dtype == torch.bfloat16 and x.is_contiguous()):
            if torch.cuda.is_current_stream_capturing():
                logger.info_once("HY4 verified transposed FP32 router captured")
            return self._return(torch.mm(x.float(), wt))
''')
insert(p,'        if not layer.allow_rocm_bf16x3_router_gemm:', '''        if hasattr(layer, "_hy4_rows"):
            layer._hy4_weight_t = None
            if (layer.weight.is_cuda and layer.weight.dtype == torch.float32
                    and layer.weight.shape == (256, 6144) and layer.bias is None):
                wt = layer.weight.T.contiguous()
                ids = torch.arange(layer._hy4_rows * 6144, device=wt.device)
                test = (ids.float() * .137).sin().bfloat16().view(-1, 6144)
                reference = layer(test)
                if layer.return_bias:
                    reference = reference[0]
                if not torch.equal(torch.mm(test.float(), wt), reference):
                    raise RuntimeError("HY4 transposed router output mismatch")
                layer._hy4_weight_t = wt
                logger.info_once("HY4 transposed FP32 router verified at weight load")
''')
print(dst,times[m,False],times[m,True])
