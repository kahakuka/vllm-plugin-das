"""Isolated two-rank IPC transport. One ordered exchange per step."""
import ctypes as C
from pathlib import Path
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
        root=Path(__file__).resolve().parents[2 if __package__ else 0]
        lib=self.lib=C.CDLL(str(root/'libtp_index.so'))
        lib.allocate.argtypes=[P,P]
        lib.open_peer.argtypes=[P,P]
        lib.release.argtypes=[P,C.c_bool]
        lib.exchange.argtypes=[P,P,I,I,P,P,P,P,P]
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
        m=x.shape[0]
        assert x.shape==(m,6144) and 0<m<=36 and x.is_contiguous()
        assert x.is_cuda and x.dtype==torch.bfloat16
        full=x.new_empty((2*m,6144))
        data=x.new_empty((2*m,6144),dtype=torch.int8)
        scales=x.new_empty((2*m,1),dtype=torch.float32)
        checked(self.lib.exchange(self.peers[self.rank],self.peers[1-self.rank],
                                  self.rank,m,x.data_ptr(),full.data_ptr(),data.data_ptr(),scales.data_ptr(),
                                  torch.cuda.current_stream().cuda_stream))
        return full,data,scales
