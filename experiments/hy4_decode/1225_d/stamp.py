"""Diagnostic variant only. Sample on-device time per layer without graph breaks."""
from pathlib import Path
import torch
import triton
import triton.language as tl
from triton.language.extra.hip import memrealtime

@triton.jit
def tick(buf, cursor, offset, advance: tl.constexpr):
    pos = tl.load(cursor)
    if advance:
        pos = (pos + 1) % 128
        tl.store(cursor,pos)
    tl.store(buf + pos*1280 + offset, memrealtime())

buf = None
layer = 0
steps = 0

def mark(slot):
    if buf is not None:
        tick[(1,)](buf,cursor,layer*16+slot,slot==0 and layer==0,num_warps=1)

def hook(i,slot):
    def run(*args):
        global layer
        layer=i
        mark(slot)
    return run

def attach(model,cfg):
    global buf,cursor
    if cfg.parallel_config.data_parallel_rank != 0:
        return
    buf=torch.zeros((128,80,16),device='cuda',dtype=torch.long)
    cursor=torch.zeros((1,),device='cuda',dtype=torch.int32)
    for i,m in enumerate(model.layers):
        a=m.self_attn
        for obj,start,end in ((m,0,15),(a,1,7),(a.indexer,2,3),(a.mla_attn,4,5),(a.o_proj,6,None),(m.mlp,8,14)):
            if obj is not None:
                obj.register_forward_pre_hook(hook(i,start))
                if end is not None:
                    obj.register_forward_hook(hook(i,end))

def dump():
    global steps,layer
    if buf is None or torch.cuda.is_current_stream_capturing():
        return
    layer=78
    mark(0)
    steps+=1
    if steps%128==0:
        import numpy as np
        np.save(Path('logs')/f'ticks_{steps:05d}.npy',buf.cpu().numpy())

if __name__=='__main__':
    from lease import check
    check()
    import time
    buf=torch.zeros((128,80,16),device='cuda',dtype=torch.long)
    cursor=torch.zeros((1,),device='cuda',dtype=torch.int32)
    for _ in range(3):
        mark(0)
        mark(1)
        torch.cuda.synchronize()
        time.sleep(.1)
    print(buf[:4,0,:2])
