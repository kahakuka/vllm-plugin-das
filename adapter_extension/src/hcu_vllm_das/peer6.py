"""Isolated 16-rank IPC transport. One ordered dispatch and combine per step."""
import ctypes as C
from .hy4_decode import LIBRARY_DIR
import torch
import torch.distributed as dist

P=C.c_void_p
I=C.c_int

def checked(code):
    if code:
        raise RuntimeError(f'EP16 HIP error {code}')

class PeerGroup:
    active = False
    def __init__(self,group):
        assert dist.get_world_size(group)==16
        self.group=group
        self.rank=dist.get_rank(group)
        lib=self.lib=C.CDLL(str(LIBRARY_DIR/'libpeer21.so'))
        lib.allocate.argtypes=[P,P]
        lib.open_peer.argtypes=[P,P]
        lib.release.argtypes=[P,C.c_bool]
        lib.scatter.argtypes=[P,I,I]+[P]*4
        lib.received.argtypes=[P,I,I]+[P]*5
        lib.gather_ep.argtypes=[P,I]+[P]*3
        lib.finish.argtypes=[P,I,I]+[P]*4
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

        PeerGroup.current = self

    def check_join(self):
        from vllm.logger import init_logger
        header=(C.c_uint*17)()
        copy=self.lib.hipMemcpy
        copy.argtypes=[P,P,C.c_size_t,I]
        checked(copy(header,self.peers[self.rank],C.sizeof(header),2))
        counters=[None]*16
        dist.all_gather_object(counters,list(header),self.group)
        if len({v for row in counters for v in row})!=1 or header[-1]%2:
            raise RuntimeError(f"EP16 capture generation mismatch {counters}")
        init_logger("vllm.hy4.ep").info_once(f"HY4 EP16 capture synchronized {header[-1]}")

    def close(self):
        torch.cuda.synchronize()
        dist.barrier(self.group)
        for i,ptr in enumerate(self.peers):
            if i!=self.rank:
                checked(self.lib.release(ptr,False))
        dist.barrier(self.group)
        checked(self.lib.release(self.peers[self.rank],True))

    def dispatch(self,x,ids,cap):
        m=x.shape[0]
        assert x.shape==(m,6144) and x.dtype==torch.bfloat16 and x.is_cuda and x.is_contiguous()
        assert 1<=m<=min(cap,72) and ids.shape==(m,8) and ids.dtype==torch.long
        assert ids.is_contiguous() and ids.device==x.device
        data=x.new_empty((16,16*cap,6144),dtype=torch.int8)
        scale=x.new_empty((16,16*cap,1),dtype=torch.float32)
        count=x.new_empty((16,),dtype=torch.int32)
        pos=x.new_empty((16*72,8),dtype=torch.int32)
        stream=torch.cuda.current_stream().cuda_stream
        checked(self.lib.scatter(self.peers,self.rank,m,x.data_ptr(),ids.data_ptr(),count.data_ptr(),stream))
        def recv():
            checked(self.lib.received(self.peers,self.rank,16*cap,data.data_ptr(),scale.data_ptr(),
                                      count.data_ptr(),pos.data_ptr(),stream))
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
        return recv
