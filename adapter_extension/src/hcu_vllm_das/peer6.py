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
        self.route=torch.empty((16*78+2,8),device="cuda",dtype=torch.int32)
        self.group=group
        self.rank=dist.get_rank(group)
        root=LIBRARY_DIR
        lib=self.lib=C.CDLL(str(root/'libpeer36.so'))
        lib.allocate.argtypes=[P,P]
        lib.open_peer.argtypes=[P,P]
        lib.release.argtypes=[P,C.c_bool]
        lib.scatter.argtypes=[P,I,I]+[P]*7
        lib.received.argtypes=[P,I,I]+[P]*5
        lib.gather_ep.argtypes=[P,I,P,P,I,P]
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

    def dispatch(self,x,ids,cap,slots):
        assert slots.dtype==torch.long and slots.shape==(257,) and slots.device==x.device and slots.is_contiguous()
        m=x.shape[0]
        assert x.shape==(m,6144) and x.dtype==torch.bfloat16 and x.is_cuda and x.is_contiguous()
        assert 1<=m<=min(cap,78) and ids.shape==(m,8) and ids.dtype==torch.long
        assert ids.is_contiguous() and ids.device==x.device
        data=x.new_empty((16,16*cap,6144),dtype=torch.int8)
        scale=x.new_empty((16,16*cap,1),dtype=torch.float32)
        count=x.new_empty((16,),dtype=torch.int32)
        pos=self.route
        self.route_cap=cap
        stream=torch.cuda.current_stream().cuda_stream
        share=m in (36,39)
        if share:
            q=x.new_empty(x.shape,dtype=torch.int8)
            scales=x.new_empty((m,1),dtype=torch.float32)
        checked(self.lib.scatter(self.peers,self.rank,m,x.data_ptr(),ids.data_ptr(),slots.data_ptr(),count.data_ptr(),
                                 q.data_ptr() if share else None,scales.data_ptr() if share else None,stream))
        def recv():
            checked(self.lib.received(self.peers,self.rank,16*cap,data.data_ptr(),scale.data_ptr(),
                                      count.data_ptr(),pos.data_ptr(),stream))
        if share:
            recv.quant=(x.data_ptr(),q,scales)
        return (data,scale),count,pos,recv

    def combine(self,y,ids,w,pos,out):
        m=ids.shape[0]
        assert pos is self.route and y.shape[1]==16*self.route_cap
        assert y.shape[0]==16 and y.shape[2]==6144 and y.dtype==out.dtype==torch.bfloat16
        assert w.shape==ids.shape==(m,8) and w.dtype==torch.float32 and ids.dtype==torch.long
        assert out.shape==(m,6144) and out.is_cuda
        assert all(t.is_contiguous() and t.device==out.device for t in (y,ids,w,pos,out))
        stream=torch.cuda.current_stream().cuda_stream
        checked(self.lib.gather_ep(self.peers,self.rank,y.data_ptr(),pos.data_ptr(),16*self.route_cap,stream))
        def recv():
            checked(self.lib.finish(self.peers,self.rank,m,ids.data_ptr(),w.data_ptr(),out.data_ptr(),stream))
        def add_shared(shared):
            assert shared.shape==out.shape and shared.dtype==out.dtype and shared.device==out.device
            assert shared.is_contiguous() and shared.data_ptr()!=out.data_ptr()
            checked(self.lib.finish_shared(self.peers,self.rank,m,ids.data_ptr(),w.data_ptr(),out.data_ptr(),shared.data_ptr(),stream))
        recv.add_shared=add_shared
        return recv
