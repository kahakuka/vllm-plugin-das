"""Exact TP2 greedy DFly reduction for two unpadded 60416-token shards."""
import torch
import triton
import triton.language as tl

@triton.jit
def _tiles(L, T, BLOCK:tl.constexpr, PARTS:tl.constexpr):
    p=tl.program_id(0)
    i=p%PARTS*BLOCK+tl.arange(0,BLOCK)
    x=tl.load(L+p//PARTS*60416+i,i<60416,-float("inf")).to(tl.float32)
    nan=x!=x
    value=tl.max(tl.where(nan,-float("inf"),x),0)
    first_nan=tl.min(tl.where(nan,i,60416),0)
    first=tl.min(tl.where(x==value,i,60416),0)
    tl.store(T+2*p,tl.where(first_nan<60416,float("nan"),value))
    tl.store(T+2*p+1,tl.where(first_nan<60416,first_nan,first))

@triton.jit
def _local(T, O, start, PARTS:tl.constexpr):
    r=tl.program_id(0)
    i=(r*PARTS+tl.arange(0,PARTS))*2
    x=tl.load(T+i)
    idx=tl.load(T+i+1).to(tl.int32)
    nan=x!=x
    value=tl.max(tl.where(nan,-float("inf"),x),0)
    first_nan=tl.min(tl.where(nan,idx,60416),0)
    first=tl.min(tl.where(x==value,idx,60416),0)
    tl.store(O+2*r,tl.where(first_nan<60416,float("nan"),value))
    tl.store(O+2*r+1,start+tl.where(first_nan<60416,first_nan,first))

@triton.jit
def _global(P, O, m, sr, sc):
    i=tl.arange(0,16)
    a=tl.load(P+i*sr,i<m,0.)
    b=tl.load(P+i*sr+2*sc,i<m,0.)
    slot=tl.where((a==a)&((b!=b)|(b>a)),3,1)
    tl.store(O+i,tl.load(P+i*sr+slot*sc,i<m,0.).to(tl.int64),i<m)

def local_pair(logits,start,block=2048):
    m,n=logits.shape
    assert logits.is_contiguous() and n==60416 and start in (0,60416)
    parts=65536//block
    tmp=logits.new_empty((m,parts,2),dtype=torch.float32)
    out=logits.new_empty((m,2),dtype=torch.float32)
    _tiles[(m*parts,)](logits,tmp,block,parts,num_warps=4)
    _local[(m,)](tmp,out,start,parts,num_warps=1)
    return out

def top(p):
    m=p.shape[0]
    assert 0<m<=16 and p.shape==(m,4) and p.dtype==torch.float32
    out=p.new_empty((m,),dtype=torch.int64)
    _global[(1,)](p,out,m,*p.stride(),num_warps=1)
    return out
