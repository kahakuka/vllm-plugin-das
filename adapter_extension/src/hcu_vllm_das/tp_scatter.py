"""Isolated two-rank IPC transport. One ordered exchange per step."""
import ctypes as C
from .hy4_decode import LIBRARY_DIR
import torch
import torch.distributed as dist

P=C.c_void_p
I=C.c_int

def checked(code):
    if code:
        raise RuntimeError(f'TP2 HIP error {code}')

class PeerGroup:
    def __init__(self,group):
        assert dist.get_world_size(group)==2
        self.group=group
        self.rank=dist.get_rank(group)
        lib=self.lib=C.CDLL(str(LIBRARY_DIR/'libtp_scatter.so'))
        lib.allocate.argtypes=[P,P]
        lib.open_peer.argtypes=[P,P]
        lib.release.argtypes=[P,C.c_bool]
        lib.exchange.argtypes=[P,P,I,I,P,P,P]
        ptr=P()
        # Opaque HIP memory handles are exchanged on the local CPU process group.
        handle=C.create_string_buffer(128)
        checked(lib.allocate(C.byref(ptr),handle))
        hs=[None]*2
        torch.cuda.synchronize()
        dist.all_gather_object(hs,handle.raw,group)
        self.peers=(P*2)()
        for i,h in enumerate(hs):
            if i==self.rank:
                self.peers[i]=ptr
            else:
                other=P()
                checked(lib.open_peer(C.byref(other),C.create_string_buffer(h)))
                self.peers[i]=other
        dist.barrier(group)

    def close(self):
        torch.cuda.synchronize()
        dist.barrier(self.group)
        for i,ptr in enumerate(self.peers):
            if i!=self.rank:
                checked(self.lib.release(ptr,False))
        dist.barrier(self.group)
        checked(self.lib.release(self.peers[self.rank],True))


    def exchange(self,x):
        m=x.shape[0]//2
        assert x.shape==(2*m,6144) and 0<m<=45 and x.is_contiguous()
        assert x.is_cuda and x.dtype==torch.bfloat16 and x.data_ptr()%16==0
        data=x.new_empty((m,6144))
        checked(self.lib.exchange(self.peers[self.rank],self.peers[1-self.rank],
                                  self.rank,m,x.data_ptr(),data.data_ptr(),
                                  torch.cuda.current_stream().cuda_stream))
        return data


def reduce_shard(layer,x,standard):
    from vllm.distributed import get_tp_group

    tp = get_tp_group()
    rows = x.shape[0]
    if (tp.world_size != 2 or rows not in (48,54,60,66,72,78,84,90)
            or x.shape != (rows,6144) or x.dtype != torch.bfloat16
            or not x.is_contiguous() or x.data_ptr()%16):
        return standard(x,0)
    verified = getattr(layer, "_scatter_verified", ())
    if rows not in verified and torch.cuda.is_current_stream_capturing():
        return standard(x,0)
    if not hasattr(tp, "_hy4_scatter"):
        tp._hy4_scatter = PeerGroup(tp.cpu_group)
    out = tp._hy4_scatter.exchange(x)
    if rows not in verified:
        if not out.equal(standard(x,0)):
            raise RuntimeError(f"HY4 TP2 reduce-scatter mismatch {rows}")
        layer._scatter_verified = (*verified,rows)
        from vllm.logger import init_logger
        init_logger("vllm.hy4.tp").info_once(f"HY4 TP2 reduce-scatter verified {rows}")
    return out
