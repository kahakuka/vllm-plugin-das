import torch
from .hy4_decode import DP_SIZE, EP_SIZE
from .peer6 import PeerGroup, P, I, checked
from .hy4_decode.hy4_head import project

def inputs(peer,hidden):
    x=hidden.contiguous()
    y=x.new_empty((x.shape[0]*DP_SIZE,6144))
    assert x.ndim == 2 and 9 <= x.shape[0] <= 15 and x.shape[1] == 6144 and x.dtype==torch.bfloat16
    lib=peer.lib
    lib.wide_in.argtypes=[P,I,I,P,P,P]
    checked(lib.wide_in(peer.peers,peer.rank,x.shape[0],x.data_ptr(),y.data_ptr(),torch.cuda.current_stream().cuda_stream))
    return y

def output(peer,logits):
    score,idx=logits.max(-1)
    assert score.shape==(logits.shape[0],) and score.numel() % DP_SIZE == 0 and 9 <= score.numel()//DP_SIZE <= 15 and score.dtype==torch.float32 and idx.dtype==torch.long
    out=idx.new_empty(score.numel()//DP_SIZE)
    lib=peer.lib
    lib.wide_out.argtypes=[P,I,I,P,P,P,P]
    checked(lib.wide_out(peer.peers,peer.rank,out.numel(),score.data_ptr(),idx.data_ptr(),out.data_ptr(),torch.cuda.current_stream().cuda_stream))
    return out

def pick(peer,x,w,cfg):
    width=120832//EP_SIZE
    tile=w.narrow(0,peer.rank//2*width,width)
    hidden=inputs(peer,x)
    if EP_SIZE == 8 and 12 <= x.shape[0] <= 15:
        return output(peer,project(hidden,tile,64,128,128,8,1,
                                   schedule_hint="memory-bound-attention",
                                   misched_regpressure=False))
    if EP_SIZE == 16:
        return output(peer,project(hidden,tile,*cfg,misched_regpressure=False))
    return output(peer,project(hidden,tile,*cfg))

CFG = (64, 128, 128, 4, 1)
