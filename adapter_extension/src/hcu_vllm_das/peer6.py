"""Isolated single-node IPC transport. One ordered dispatch and combine per step."""
import ctypes as C
from contextlib import contextmanager
from .hy4_decode import LIBRARY_DIR, EP_SIZE, LOCAL_EXPERTS
import torch
import torch.distributed as dist

P=C.c_void_p
I=C.c_int

def checked(code):
    if code:
        raise RuntimeError(f'EP{EP_SIZE} HIP error {code}')

class PeerGroup:
    active = False
    def __init__(self,group):
        assert dist.get_world_size(group)==EP_SIZE
        self.route=torch.empty((EP_SIZE*90+2,8),device="cuda",dtype=torch.int32)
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
        hs=[None]*EP_SIZE
        torch.cuda.synchronize()
        dist.all_gather_object(hs,handle.raw,group)
        self.peers=(P*EP_SIZE)()
        for i,h in enumerate(hs):
            if i==self.rank:
                self.peers[i]=ptr
            else:
                other=P()
                checked(lib.open_peer(C.byref(other),C.create_string_buffer(h)))
                self.peers[i]=other
        dist.barrier(group)

        lib.signal_peer.argtypes=[P,I,P]
        lib.receive_base.argtypes=[P]
        lib.receive_base.restype=P
        self.destinations=torch.tensor([lib.receive_base(peer) for peer in self.peers],
                                       device="cuda",dtype=torch.int64)
        PeerGroup.current = self

    def check_join(self):
        from vllm.logger import init_logger
        header=(C.c_uint*(EP_SIZE+1))()
        copy=self.lib.hipMemcpy
        copy.argtypes=[P,P,C.c_size_t,I]
        checked(copy(header,self.peers[self.rank],C.sizeof(header),2))
        counters=[None]*EP_SIZE
        dist.all_gather_object(counters,list(header),self.group)
        if len({v for row in counters for v in row})!=1 or header[-1]%2:
            raise RuntimeError(f"EP{EP_SIZE} capture generation mismatch {counters}")
        init_logger("vllm.hy4.ep").info_once(f"HY4 EP{EP_SIZE} capture synchronized {header[-1]}")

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
        assert 1<=m<=min(cap,90) and ids.shape==(m,8) and ids.dtype==torch.long
        assert ids.is_contiguous() and ids.device==x.device
        data=x.new_empty((LOCAL_EXPERTS,EP_SIZE*cap,6144),dtype=torch.int8)
        scale=x.new_empty((LOCAL_EXPERTS,EP_SIZE*cap,1),dtype=torch.float32)
        count=x.new_empty((LOCAL_EXPERTS,),dtype=torch.int32)
        pos=self.route
        self.route_cap=cap
        stream=torch.cuda.current_stream().cuda_stream
        share=m in (27,30,33,36,39,42,45)
        if share:
            q=x.new_empty(x.shape,dtype=torch.int8)
            scales=x.new_empty((m,1),dtype=torch.float32)
        checked(self.lib.scatter(self.peers,self.rank,m,x.data_ptr(),ids.data_ptr(),slots.data_ptr(),count.data_ptr(),
                                 q.data_ptr() if share else None,scales.data_ptr() if share else None,stream))
        unpacked = False
        def recv():
            if unpacked:
                return
            checked(self.lib.received(self.peers,self.rank,EP_SIZE*cap,data.data_ptr(),scale.data_ptr(),
                                      count.data_ptr(),pos.data_ptr(),stream))
        if share:
            recv.quant = quant = (x.data_ptr(),q,scales)
            if torch.cuda.is_current_stream_capturing() and m in (36,39,42,45) and cap==90:
                def finished():
                    nonlocal unpacked
                    assert not unpacked and torch.cuda.current_stream().cuda_stream == stream
                    unpacked=True
                    from vllm.logger import init_logger
                    init_logger("vllm.hy4.ep").info_once(f"HY4 overlapped EP{EP_SIZE} dispatch with gate {m}")

                def start_gate(start, input_):
                    from hcu_adapter.kernels.shared_split72 import pending_gate
                    token = pending_gate.set((m, self.rank, EP_SIZE, self.peers[self.rank], data, scale, pos, count, finished))
                    try:
                        start(input_, quant)
                    finally:
                        pending_gate.reset(token)
                recv.start_gate = start_gate
        return (data,scale),count,pos,recv

    def combine(self,y,ids,w,pos,out,defer=False):
        m=ids.shape[0]
        assert pos is self.route and y.shape[1]==EP_SIZE*self.route_cap
        assert y.shape[0]==LOCAL_EXPERTS and y.shape[2]==6144 and y.dtype==out.dtype==torch.bfloat16
        assert w.shape==ids.shape==(m,8) and w.dtype==torch.float32 and ids.dtype==torch.long
        assert out.shape==(m,6144) and out.is_cuda
        assert all(t.is_contiguous() and t.device==out.device for t in (y,ids,w,pos,out))
        stream=torch.cuda.current_stream().cuda_stream
        def gather():
            checked(self.lib.gather_ep(self.peers,self.rank,y.data_ptr(),pos.data_ptr(),EP_SIZE*self.route_cap,stream))
        def recv():
            checked(self.lib.finish(self.peers,self.rank,m,ids.data_ptr(),w.data_ptr(),out.data_ptr(),stream))
        def add_shared(shared):
            assert shared.shape==out.shape and shared.dtype==out.dtype and shared.device==out.device
            assert shared.is_contiguous() and shared.data_ptr()!=out.data_ptr()
            checked(self.lib.finish_shared(self.peers,self.rank,m,ids.data_ptr(),w.data_ptr(),out.data_ptr(),shared.data_ptr(),stream))
        if defer and m in (39,42,45) and torch.cuda.is_current_stream_capturing():
            from hcu_adapter.kernels.shared_split72 import pending_combine

            @contextmanager
            def overlap_down():
                sent = False
                def notify():
                    nonlocal sent
                    assert not sent and torch.cuda.current_stream().cuda_stream == stream
                    checked(self.lib.signal_peer(self.peers,self.rank,stream))
                    sent = True
                    from vllm.logger import init_logger
                    init_logger("vllm.hy4.ep").info_once(f"HY4 overlapped EP{EP_SIZE} combine with down {m}")

                token = pending_combine.set((m,EP_SIZE,y,pos,self.destinations,notify))
                try:
                    yield
                finally:
                    pending_combine.reset(token)
                if not sent:
                    gather()

            recv.overlap_down = overlap_down
        else:
            gather()
        recv.add_shared=add_shared
        return recv
