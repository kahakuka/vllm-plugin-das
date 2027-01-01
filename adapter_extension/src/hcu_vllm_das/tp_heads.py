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

class _Mailbox:
    dtype = torch.bfloat16
    def __init__(self, ptr):
        self.ptr = ptr
    def data_ptr(self):
        return self.ptr


def local_indices(rows):
    # All 78 target layers (including those reusing earlier top-k results)
    # must have verified TP2 attention for this exact graph size.
    if rows not in (54, 60, 66, 72, 78, 84, 90):
        return False
    from vllm.distributed import get_tp_group
    from vllm.logger import init_logger
    peer = getattr(get_tp_group(), "_hy4_heads", None)
    if peer is None or not torch.cuda.is_current_stream_capturing():
        return False
    ready = sum(sink is not None and n == rows for sink, n in peer.sinks)
    if ready != 78 or (rows % 12 and not getattr(peer, "boundary_ok", {}).get(rows, False)):
        return False
    init_logger("vllm.hy4.tp").info_once(f"HY4 TP2 local index graph {rows} verified sinks {ready}")
    return True


def check_boundary(gathered, m, rows):
    from vllm.distributed import get_tp_group
    peer = getattr(get_tp_group(), "_hy4_heads", None)
    if peer is None or torch.cuda.is_current_stream_capturing():
        return
    # Both ranks calculate the boundary request for odd batch sizes.
    if not hasattr(peer, "boundary_ok"):
        peer.boundary_ok = {}
    peer.boundary_ok[rows] = peer.boundary_ok.get(rows, True) and gathered[m-6:m].equal(gathered[m:m+6])


class PeerGroup:
    def __init__(self,group):
        assert dist.get_world_size(group)==2
        self.group=group
        self.rank=dist.get_rank(group)
        self.blocks=8
        root=LIBRARY_DIR
        lib=self.lib=C.CDLL(str(root/'libtp_heads.so'))
        lib.allocate.argtypes=[P,P]
        lib.open_peer.argtypes=[P,P]
        lib.release.argtypes=[P,C.c_bool]
        lib.exchange.argtypes=[P,P,I,I,I,P,P,P,P,P,P,P]
        lib.compact.argtypes=[P,P,I,I,I,P,P,P]
        lib.compact_rot.argtypes=[P,P,I,I,I,P,P,P,I,P,I,I,P,P]
        lib.collect.argtypes=[P,P,I,I,I,P,P,P,P,P,P]
        lib.wait_merged.argtypes=[P,P,P]
        self.collect_blocks=4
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
        # Non-owning view of Mail.merged. close() owns the HIP allocation.
        device=torch.device("cuda",torch.cuda.current_device())
        storage=torch._C._construct_storage_from_data_pointer(
            ptr.value,device,90*32*512*2)
        self.merged=torch.empty(0,dtype=torch.bfloat16,device=device).set_(
            storage,0,(90,32,512))

    def close(self):
        self.merged=None
        torch.cuda.synchronize()
        dist.barrier(self.group)
        for i,ptr in enumerate(self.peers):
            if i!=self.rank:
                checked(self.lib.release(ptr,False))
        dist.barrier(self.group)
        checked(self.lib.release(self.peers[self.rank],True))


    def compact_query(self, x, weights, rope=None, local=False):
        from .hy4_decode.qpack72 import _pack
        rows = x.shape[0] // 2
        raw = x.view(rows, 64, 256) if local else x.new_empty((rows, 64, 256))
        out = x.new_empty((rows, 9, 2, 4, 4, 16, 2, 4))
        args = (self.peers[self.rank], self.peers[1-self.rank], self.rank, rows,
                x.stride(0)//8, x.data_ptr(), raw.data_ptr())
        stream = torch.cuda.current_stream().cuda_stream
        if local:
            assert rope is None
        elif rope is None:
            checked(self.lib.compact(*args, stream))
        else:
            key, pos, cache = rope
            checked(self.lib.compact_rot(*args, key.data_ptr(), key.stride(0)//2,
                    pos.data_ptr(), *pos.stride(), cache.data_ptr(), stream))
        _pack[(4, 1, 64)](raw, weights, raw[:, :, 192:], out, rows, 16384,
                          64, 128, 64, num_warps=2, num_stages=1,
                          schedule_hint="memory-bound-attention")
        return out

    def exchange(self,x,m=None,l=None,out=None):
        q=m is None
        rows=x.shape[0]//2 if q else x.shape[0]
        assert x.is_contiguous() and x.dtype==torch.bfloat16 and 0<rows<=45
        assert x.shape==((2*rows,32,576) if q else (rows,64,512))
        if out is None:
            out=x.new_empty((rows,64,576) if q else (2*rows,32,512))
        om=ol=None
        if not q:
            om=m.new_empty(2*rows,32)
            ol=l.new_empty(2*rows,32)
        checked(self.lib.exchange(self.peers[self.rank],self.peers[1-self.rank],
                self.rank,rows,4 if q else self.blocks,*(None if a is None else a.data_ptr() for a in (x,m,l,out,om,ol)),
                torch.cuda.current_stream().cuda_stream))
        return out if q else (out,om,ol)

    def run(self,q,kv,ids,scale,counts,out=None,sink=None,output_only=False,verify_direct=False):
        rows=q.shape[0]//2
        sl=slice(rows*self.rank,rows*(self.rank+1))
        early=getattr(self, "early", None)
        if early is not None and early[0].data_ptr()==q.data_ptr() and early[0].stride()==q.stride():
            query=early[1]
            if not getattr(self, "checked_early", False):
                ref=self.exchange(q)
                if torch.cuda.is_current_stream_capturing():
                    query=ref
                elif not query.equal(ref):
                    raise RuntimeError("HY4 early exchange mismatch")
                else:
                    self.checked_early=True
                    from vllm.logger import init_logger
                    init_logger(__name__).info_once("HY4 early TP2 exchange verified")
        else:
            query=self.exchange(q)
        # A captured projection consumes the result before the next exchange.
        direct=output_only and out is None and (verify_direct or torch.cuda.is_current_stream_capturing())
        if direct:
            out=self.merged[:rows*2]
        elif out is None:
            out=q.new_empty((rows*2,32,512))
        assert out.is_contiguous() and out.shape==(rows*2,32,512) and rows in (27,30,33,36,39,42,45)
        offset=self.rank*rows*32*512*2 if direct else 0
        remote=_Mailbox(self.peers[1-self.rank]+offset)
        m,l=fused(query,kv,ids[sl],scale,sink,None if counts is None else counts.view(-1)[sl],
                  out,remote,self.rank,output_only)
        if direct:
            checked(self.lib.wait_merged(self.peers[self.rank],self.peers[1-self.rank],
                                         torch.cuda.current_stream().cuda_stream))
            return out,None,None
        om=ol=None
        if not output_only:
            om,ol=m.new_empty(rows*2,32),l.new_empty(rows*2,32)
        checked(self.lib.collect(self.peers[self.rank],self.peers[1-self.rank],
                self.rank,rows,self.collect_blocks,
                *(None if a is None else a.data_ptr() for a in (m,l,out,om,ol)),
                torch.cuda.current_stream().cuda_stream))
        return out,om,ol

"""Diagnostic fused 64-head D576 attention, one kernel block per group of selected keys."""
import torch
import triton
import triton.language as tl

@triton.jit
def _load_query(Q, r, sq, sh, chunk:tl.constexpr, TILED:tl.constexpr):
    if TILED:
        x = tl.load(Q + r * sq + chunk * 4096 + tl.arange(0, 4096))
        tiles = tl.reshape(x, (2, 4, 4, 16, 2, 4))
        return tl.reshape(tl.trans(tiles, 1, 3, 0, 4, 2, 5), (64, 64))
    else:
        return tl.load(Q + r * sq + tl.arange(0, 64)[:, None] * sh
                       + chunk * 64 + tl.arange(0, 64)[None, :])


@triton.jit
def _cache_part(Q,KV,I,V,M,L,scale, sq, sh, sk, si, size, Counts,
             N:tl.constexpr, D:tl.constexpr, REUSE:tl.constexpr, FORWARD:tl.constexpr, TILED:tl.constexpr=False):
    p=tl.program_id(0)
    r=p//(2048//N)
    h=tl.arange(0,64)
    col=tl.arange(0,N)
    ids=tl.load(I+r*si+p%(2048//N)*N+col)
    valid=(ids>=0)&(ids<size)
    if Counts is not None:
        valid=valid & (p%(2048//N)*N+col < tl.load(Counts+r))
    k=KV+tl.where(valid,ids,0)[:,None]*sk
    d=tl.arange(0,64)
    logits=tl.dot(_load_query(Q,r,sq,sh,8,TILED),tl.trans(tl.load(k+512+d[None,:])))
    keys=()
    for j in tl.static_range(512//D):
        cols=j*D+tl.arange(0,D)
        kv=tl.load(k+cols[None,:])
        if REUSE:
            keys+=(kv,)
        logits=tl.dot(_load_query(Q,r,sq,sh,j,TILED),tl.trans(kv),logits)
    logits=tl.where(valid[None,:],logits*scale,-float('inf'))
    m=tl.max(logits,axis=1)
    exp=tl.exp(logits-tl.where(m==-float('inf'),0.,m)[:,None])
    total=tl.sum(exp,axis=1)
    if M is not None:
        tl.store(M+p*64+h,m)
    tl.store(L+p*64+h,m+tl.log(total))
    norm=(exp/tl.where(total>0,total,1.)[:,None]).to(tl.bfloat16)
    for i in tl.static_range(512//D):
        idx=i if FORWARD else 512//D-1-i
        cols=idx*D+tl.arange(0,D)
        if REUSE:
            value=keys[i] if FORWARD else keys[512//D-1-i]
        else:
            value=tl.load(k+cols[None,:])
        out=tl.dot(norm,value)
        if TILED and M is None:
            # Match the native 16x16 MMAC accumulator layout on gfx938.
            tiles = tl.reshape(out, (4, 16, 2, 2, 4, 4))
            vector = tl.trans(tiles, 2, 0, 4, 1, 3, 5)
            tl.store(V + p*32768 + idx*4096 + tl.arange(0, 4096),
                     tl.reshape(vector, (4096,)), cache_modifier=".cs")
        else:
            tl.store(V+p*32768+h[:,None]*512+cols[None,:],out,cache_modifier=".cs")

@triton.jit
def _merge_tiles(V, L, S, O, Remote, RANK:tl.constexpr):
    # Eight heads by 32 channels. Preserve the 32-part reduction order.
    pid = tl.program_id(0)
    # Start with the last rows produced and issue peer stores first.
    row = tl.num_programs(1) - 1 - tl.program_id(1)
    side = (pid // 64) ^ (1 - RANK)
    first = side * 32 + (pid // 16 % 4) * 8
    part = tl.arange(0, 32)
    heads = tl.arange(0, 8)
    head = first + heads
    x = tl.load(L + (row * 32 + part[:, None]) * 64 + head[None, :])
    peak = tl.max(x, 0)
    if S is not None:
        sink = tl.load(S + head)
        peak = tl.maximum(peak, sink)
    peak = tl.where(peak == -float('inf'), 0., peak)
    w = tl.exp(x - peak[None, :])
    z = tl.sum(w, 0)
    if S is not None:
        z += tl.exp(sink - peak)

    u = tl.arange(0, 4) + (pid % 16) * 4
    t = tl.arange(0, 8)
    base = (row*32 + part)*32768 + first//16*512 + first%16*8
    ix = u//8*4096 + u//4%2*2048 + u%4*128
    addr = (base[:, None, None, None] + ix[None, :, None, None]
            + heads[None, None, :, None]*8 + t[None, None, None, :])
    v = tl.load(V + addr).to(tl.float32)
    y = tl.sum(tl.where(w[:, None, :, None] > 0., v*w[:, None, :, None], 0.), 0)
    col = (pid%16*32 + u[:, None]%4*4 + t[None, :]//4*16 + t[None, :]%4)
    dst = tl.where(side == RANK, O + RANK*tl.num_programs(1)*32*512, Remote)
    tl.store(dst + (row*32 + head[None, :, None]%32)*512 + col[:, None, :],
             tl.where(z[None, :, None] > 0, y/z[None, :, None], 0.))


@triton.jit
def _cache_merge(V, M, L, S, O, OM, OL, Remote, RANK:tl.constexpr, PARTS: tl.constexpr, SINK: tl.constexpr, BLOCK: tl.constexpr, HEAD_FIRST: tl.constexpr):
    if HEAD_FIRST and BLOCK == 256 and M is None:
        # Schedule both halves together, alternating remote and local groups of 16 heads.
        pid = tl.program_id(0)
        row = tl.program_id(1)
        side = (pid // 32 % 2) ^ (1 - RANK)
        head = side * 32 + (pid // 64) * 16 + pid // 2 % 16
        split = pid % 2
    else:
        row = tl.program_id(1) if HEAD_FIRST else tl.program_id(0)
        head = tl.program_id(0) if HEAD_FIRST else tl.program_id(1)
        split = tl.program_id(2)
    i = (row * PARTS + tl.arange(0, PARTS)) * 64 + head
    # Fully masked partitions store -inf + log(0) in L.
    x = tl.load(L + i)
    peak = tl.max(x, 0)
    if SINK:
        sink = tl.load(S + head)
        peak = tl.maximum(peak, sink)
    peak = tl.where(peak == -float('inf'), 0., peak)
    w = tl.exp(x - peak)
    z = tl.sum(w, 0)
    j = row * 64 + head
    if M is not None:
        if tl.program_id(2) == 0:
            tl.store(OM + j, tl.max(tl.load(M + i), 0))
            tl.store(OL + j, tl.where(z > 0, peak + tl.log(z), float('inf')))
    if SINK:
        z += tl.exp(sink - peak)
    cols = split * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(V + i[:, None] * 512 + cols[None, :]).to(tl.float32)
    y = tl.sum(tl.where(w[:, None] > 0, v * w[:, None], 0.), 0)
    base = (row * 32 + head % 32) * 512
    dest = tl.where(head // 32 == RANK, O + RANK * tl.num_programs(1) * 32 * 512, Remote)
    tl.store(dest + base + cols, tl.where(z > 0, y / z, 0.))


def fused(q,kv,ids,scale,sink,counts,out,remote,rank,output_only):
    rows=q.shape[0]
    parts=32
    v=q.new_empty(rows*parts,64,512)
    l=q.new_empty((rows*parts,64),dtype=torch.float32)
    m=om=ol=None
    if not output_only:
        m=torch.empty_like(l)
        om,ol=m.new_empty(rows,64),l.new_empty(rows,64)
    _cache_part[(rows*parts,)](q,kv,ids,v,m,l,scale,q.stride(0),q.stride(1),kv.stride(0),ids.stride(0),
            kv.shape[0],counts,64,64,True,True,q.ndim==8,num_warps=4,num_stages=1,
            waves_per_eu=1,max_memory_cluster_dwords=32,matrix_instr_nonkdim=16,misched_regpressure=False,
            enable_v_mmac_cluster=int(q.ndim == 8))
    if output_only and q.ndim == 8:
        _merge_tiles[(128, rows)](v, l, sink, out, remote, rank,
                                  num_warps=1, misched_regpressure=False)
        return None, None
    _cache_merge[(128,rows,1) if output_only else (64,rows,2)](v,m,l,sink,out,om,ol,remote,rank,parts,sink is not None,256,True,num_warps=1,misched_regpressure=False)
    return om,ol
