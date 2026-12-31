import torch
from .hy4_decode import DP_SIZE, EP_SIZE
from .peer6 import PeerGroup, P, I, checked
from .hy4_decode.hy4_head import project

def inputs(peer,hidden):
    x=hidden.contiguous()
    y=x.new_empty((13*DP_SIZE,6144))
    assert x.shape==(13,6144) and x.dtype==torch.bfloat16
    lib=peer.lib
    lib.wide_in.argtypes=[P,I,P,P,P]
    checked(lib.wide_in(peer.peers,peer.rank,x.data_ptr(),y.data_ptr(),torch.cuda.current_stream().cuda_stream))
    return y

def output(peer,logits):
    score,idx=logits.max(-1)
    assert score.shape==(13*DP_SIZE,) and score.dtype==torch.float32 and idx.dtype==torch.long
    out=idx.new_empty(13)
    lib=peer.lib
    lib.wide_out.argtypes=[P,I,P,P,P,P]
    checked(lib.wide_out(peer.peers,peer.rank,score.data_ptr(),idx.data_ptr(),out.data_ptr(),torch.cuda.current_stream().cuda_stream))
    return out

def pick(peer,x,w,cfg):
    width=120832//EP_SIZE
    tile=w.narrow(0,peer.rank//2*width,width)
    return output(peer,project(inputs(peer,x),tile,*cfg))

CFG = (64, 128, 128, 4, 1)
