"""Exercise identical loads on native DeepEP and the EP16 peer transfer, outside vLLM."""
import json
import sys
from pathlib import Path
from statistics import median
from datetime import timedelta
import torch
import torch.distributed as dist
import deep_ep
from lease import check
from peer39 import PeerGroup
from fill_ep16 import fill,fill_tokens

def compare(a,b):
    (q,s),c,z=a
    (u,v),d,y=b
    if not torch.equal(c,d):
        raise RuntimeError(f'counts mismatch {c.tolist()} {d.tolist()}')
    diff=[0,0,int((z!=y).sum())]
    def rows(data,scales):
        ns=c.tolist()
        nmax=max(ns)
        a=data[:,:nmax].contiguous().cpu().numpy()
        b=scales[:,:nmax].contiguous().cpu().numpy()
        for e,n in enumerate(ns):
            yield sorted((a[e,i].tobytes(),b[e,i].tobytes()) for i in range(n))
    for left,right in zip(rows(q,s),rows(u,v)):
        for (a,b),(f,g) in zip(left,right):
            if a!=f:diff[0]+=sum(i!=j for i,j in zip(a,f))
            diff[1]+=int(b!=g)
    return diff

def main(rank,folder):
    torch.cuda.set_device(rank)
    torch.manual_seed(321+rank)
    dist.init_process_group('gloo',init_method="file://"+str(folder/"group"),
                            world_size=16,rank=rank,timeout=timedelta(seconds=80))
    group=dist.group.WORLD
    cap=72
    size=deep_ep.Buffer.get_low_latency_rdma_size_hint(cap,6144,16,256)
    buf=deep_ep.Buffer(group,4096*1024**2,size,low_latency_mode=True,num_qps_per_rank=16,explicitly_destroy=True)
    peer=PeerGroup(group)
    stream=torch.cuda.Stream()
    with torch.cuda.stream(stream):
        from check_wire_modes import probe
        import ctypes as C
        import time
        lib=C.CDLL(str(Path("libpeer39.so").resolve()))
        sample=lib.sample_timers
        sample.argtypes=[C.c_void_p,C.c_void_p]
        buf_t=torch.empty(2,dtype=torch.int64,device='cuda')
        def read():
            assert sample(buf_t.data_ptr(),stream.cuda_stream)==0
            return (*buf_t.tolist(),time.monotonic())
        read()
        a,b,t=read()
        time.sleep(.2)
        x,y,u=read()
        mhz=(x-a)/(u-t)/1e6
        print("timer MHz",rank,round(mhz,2),round((y-b)/(u-t)/1e6,2),flush=True)
        assert 24<mhz<26, mhz
        probe(buf,cap,rank)
        results=[]
        source=torch.randn(16,6144,device='cuda',dtype=torch.bfloat16)
        temp=torch.empty((16,16*cap,6144),device='cuda',dtype=torch.bfloat16)
        for m,bias in [(24,0.),(24,1.25),(27,0.),(30,1.25),(33,0.),(36,1.25),(1+rank*3,0.),(72,0.)]:
            check()
            x=torch.randn(m,6144,dtype=torch.bfloat16,device='cuda')
            scores=torch.randn(m,256)
            scores[:,:16]+=bias
            w,ids=scores.topk(8)
            ids,w=ids.cuda(),w.softmax(1).cuda()
            shared=torch.randn_like(x)
            slots=torch.cat((torch.randperm(256),torch.tensor([-1]))).cuda()
            def native():
                pair,counts,handle,_,hook=buf.low_latency_dispatch(
                    x,slots[ids],w,cap,256,quant_type=1,quant_group_size=0,return_recv_hook=True)
                hook()
                fill_tokens[(16*16*cap,)](source,temp,counts,16*cap,pair[0])
                out,_,hook=buf.low_latency_combine(temp,slots[ids],w,handle,return_recv_hook=True)
                hook()
                return pair,counts,shared+out
            def compare_local(quant):
                from lightop import op
                q,s=quant
                rq,rs=torch.empty_like(q),torch.empty_like(s)
                smooth=torch.ones(6144,dtype=torch.float32,device=x.device)
                op.per_token_dynamic_quant_int8(rq,x,rs,smooth,False,-1.0)
                assert torch.equal(rq,q) and torch.equal(rs,s), (rank,(q!=rq).sum(),(s!=rs).sum())
            local=[]
            def candidate():
                pair,counts,pos,hook=peer.dispatch(x,ids,cap,slots)
                local.append(hook.local_quant)
                hook()
                fill_tokens[(16*16*cap,)](source,temp,counts,16*cap,pair[0])
                out=torch.empty_like(x)
                peer.combine(temp,ids,w,pos,out).add_shared(shared)
                return pair,counts,out
            ref=native()
            cand=candidate()
            compare_local(local[-1])
            diff=compare(ref,cand)
            if rank==0:print('eager q/scale/combine differences',diff,flush=True)
            graphs=[]
            times=[]
            for f in (native,candidate):
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=stream):
                    out=f()
                graphs.append((graph,out))
                a,b=[torch.cuda.Event(enable_timing=True) for _ in (1,2)]
                samples=[]
                for step in range(5):
                    dist.barrier()
                    a.record()
                    for _ in range(32):graph.replay()
                    b.record()
                    b.synchronize()
                    samples.append(a.elapsed_time(b)*1000/32)
                times.append(median(samples))
            for j in range(5):
                x.normal_()
                shared.normal_()
                source.normal_()
                ids.copy_(torch.randn(m,256).topk(8).indices)
                if j==3 and m>=3:
                    x[0].zero_()
                    x[1].fill_(1.e-13)
                    x[2,:5]=torch.tensor((127.,.5,-.5,1.5,-1.5),device=x.device)
                if j==4:ids[:,0].fill_(-1)
                for g,_ in graphs:g.replay()
                compare_local(local[-1])
                d=compare(graphs[0][1],graphs[1][1])
                if rank==0 and any(d):print('step',j,'diff',d,flush=True)
                diff=[i+j for i,j in zip(diff,d)]
            results.append((diff,times))
            if rank==0:print('replay',bias,diff,times,flush=True)
    peer.close()
    buf.destroy()
    dist.destroy_process_group()
    (folder/str(rank)).write_text(json.dumps(results))

if __name__=='__main__':
    if len(sys.argv)>1:
        main(int(sys.argv[1]),Path(sys.argv[2]))
    else:
        from tune_narrow import run
        values=run(72,'check_peer39.py')
        for b in range(8):
            diff=[sum(v[b][0][j] for v in values) for j in range(3)]
            times=[median(v[b][1][j] for v in values) for j in range(2)]
            print('16 ranks',b,'errors',diff,'native/peer us',times)
        assert all(not any(v[b][0]) for v in values for b in range(8))
        print('verified EP16')
