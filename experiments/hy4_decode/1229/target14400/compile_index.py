"""Compile the fixed gfx938 index specializations without dispatching to a GPU."""
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from index_rotate import _index
for group in (1,2,4,8):
    cfg=dict(PS=71,PT=1,WS=160,LO=-448.,HI=448.,G=group)
    params=['*bf16','*bf16','*bf16','*i64','*bf16','*fp8e4nv','*bf16','*fp32']+['constexpr']*6
    src=ASTSource(_index,signature=dict(zip(_index.arg_names,params)),constexprs=cfg)
    kernel=triton.compile(src,target=GPUTarget('hip','gfx938',64),options=dict(num_warps=1))
    print('compiled',group,kernel.name)
