"""Isolated 16-rank IPC transport. One ordered dispatch and combine per step."""
import ctypes as C
from pathlib import Path
import torch
import torch.distributed as dist

P=C.c_void_p
I=C.c_int

def checked(code):
    if code:
        raise RuntimeError(f'EP16 HIP error {code}')

class PeerGroup:
    def __init__(self,group):
        assert dist.get_world_size(group)==16
        self.group=group
        self.rank=dist.get_rank(group)
        root=Path(__file__).resolve().parents[2 if __package__ else 0]
        lib=self.lib=C.CDLL(str(root/'libpeer39.so'))
        lib.allocate.argtypes=[P,P]
        lib.open_peer.argtypes=[P,P]
        lib.release.argtypes=[P,C.c_bool]
        lib.scatter.argtypes=[P,I,I]+[P]*7
        lib.received.argtypes=[P,I,I]+[P]*5
        lib.gather_ep.argtypes=[P,I]+[P]*3
        lib.finish.argtypes=[P,I,I]+[P]*4
        lib.finish_shared.argtypes=[P,I,I]+[P]*5
        ptr=P()
        # Opaque HIP memory handles are exchanged on the local CPU process group.
        handle=C.create_string_buffer(128)
        checked(lib.allocate(C.byref(ptr),handle))
        hs=[None]*16
        torch.cuda.synchronize()
        dist.all_gather_object(hs,handle.raw,group)
        self.peers=(P*16)()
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

    def dispatch(self,x,ids,cap,slots):
        assert slots.dtype==torch.long and slots.shape==(257,) and slots.device==x.device and slots.is_contiguous()
        m=x.shape[0]
        assert x.shape==(m,6144) and x.dtype==torch.bfloat16 and x.is_cuda and x.is_contiguous()
        assert 1<=m<=min(cap,72) and ids.shape==(m,8) and ids.dtype==torch.long
        assert ids.is_contiguous() and ids.device==x.device
        data=x.new_empty((16,16*cap,6144),dtype=torch.int8)
        scale=x.new_empty((16,16*cap,1),dtype=torch.float32)
        count=x.new_empty((16,),dtype=torch.int32)
        pos=x.new_empty((16*72,8),dtype=torch.int32)
        stream=torch.cuda.current_stream().cuda_stream
        codes=torch.empty_like(x,dtype=torch.int8)
        scales=x.new_empty((m,1),dtype=torch.float32)
        checked(self.lib.scatter(self.peers,self.rank,m,x.data_ptr(),ids.data_ptr(),slots.data_ptr(),count.data_ptr(),codes.data_ptr(),scales.data_ptr(),stream))
        def recv():
            checked(self.lib.received(self.peers,self.rank,16*cap,data.data_ptr(),scale.data_ptr(),
                                      count.data_ptr(),pos.data_ptr(),stream))
        recv.local_quant=(codes,scales)
        return (data,scale),count,pos,recv

    def combine(self,y,ids,w,pos,out):
        m=ids.shape[0]
        assert y.shape[0]==16 and y.shape[2]==6144 and y.dtype==out.dtype==torch.bfloat16
        assert w.shape==ids.shape==(m,8) and w.dtype==torch.float32 and ids.dtype==torch.long
        assert out.shape==(m,6144) and out.is_cuda
        assert all(t.is_contiguous() and t.device==out.device for t in (y,ids,w,pos,out))
        stream=torch.cuda.current_stream().cuda_stream
        checked(self.lib.gather_ep(self.peers,self.rank,y.data_ptr(),pos.data_ptr(),stream))
        def recv():
            checked(self.lib.finish(self.peers,self.rank,m,ids.data_ptr(),w.data_ptr(),out.data_ptr(),stream))
        def add_shared(shared):
            assert shared.shape==out.shape and shared.dtype==out.dtype and shared.device==out.device
            assert shared.is_contiguous() and shared.data_ptr()!=out.data_ptr()
            checked(self.lib.finish_shared(self.peers,self.rank,m,ids.data_ptr(),w.data_ptr(),out.data_ptr(),shared.data_ptr(),stream))
        recv.add_shared=add_shared
        return recv
