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
from ep16 import PeerGroup
from fill_narrow import fill,fill_tokens

def compare(a,b):
    (q,s),c,z=a
    (u,v),d,y=b
    if not torch.equal(c,d):
        raise RuntimeError(f'counts mismatch {c.tolist()} {d.tolist()}')
    diff=[0,0,int((z!=y).sum())]
    for e,n in enumerate(c.tolist()):
        if not n: continue
        l=q[e,:n]
        r=u[e,:n]
        # Lexicographic byte comparison, independent of arrival order.
        def order(x):
            prefix=x[:,:6].long()+128
            return (prefix << (torch.arange(6,device=x.device)*8)).sum(1).argsort()
        i,j=order(l),order(r)
        diff[0]+=int((l[i]!=r[j]).sum())
        diff[1]+=int((s[e,:n].reshape(n)[i]!=v[e,:n].reshape(n)[j]).sum())
    return diff

def main(rank,folder):
    torch.cuda.set_device(rank)
    torch.manual_seed(321+rank)
    dist.init_process_group('gloo',init_method="file://"+str(folder/"group"),
                            world_size=16,rank=rank,timeout=timedelta(seconds=80))
    group=dist.group.WORLD
    cap=54
    size=deep_ep.Buffer.get_low_latency_rdma_size_hint(cap,6144,16,256)
    buf=deep_ep.Buffer(group,4096*1024**2,size,low_latency_mode=True,num_qps_per_rank=16,explicitly_destroy=True)
    peer=PeerGroup(group)
    stream=torch.cuda.Stream()
    with torch.cuda.stream(stream):
        from check_wire_modes import probe
        probe(buf,cap,rank)
        results=[]
        source=torch.randn(16,6144,device='cuda',dtype=torch.bfloat16)
        temp=torch.empty((16,16*cap,6144),device='cuda',dtype=torch.bfloat16)
        for bias in (0.,1.25):
            check()
            x=torch.randn(24,6144,dtype=torch.bfloat16,device='cuda')
            scores=torch.randn(24,256)
            scores[:,:16]+=bias
            w,ids=scores.topk(8)
            ids,w=ids.cuda(),w.softmax(1).cuda()
            def native():
                pair,counts,handle,_,hook=buf.low_latency_dispatch(
                    x,ids,w,cap,256,quant_type=1,quant_group_size=0,return_recv_hook=True)
                hook()
                if bias:
                    fill_tokens[(16*384,)](source,temp,counts,16*cap,pair[0])
                else:
                    fill[(16*384,)](source,temp,counts,16*cap)
                out,_,hook=buf.low_latency_combine(temp,ids,w,handle,return_recv_hook=True)
                hook()
                return pair,counts,out
            def candidate():
                pair,counts,pos=peer.dispatch(x,ids,cap)
                if bias:
                    fill_tokens[(16*384,)](source,temp,counts,16*cap,pair[0])
                else:
                    fill[(16*384,)](source,temp,counts,16*cap)
                out=peer.combine(temp,ids,w,pos,torch.empty_like(x))
                return pair,counts,out
            ref=native()
            cand=candidate()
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
                for step in range(7):
                    dist.barrier()
                    a.record()
                    for _ in range(32):graph.replay()
                    b.record()
                    b.synchronize()
                    samples.append(a.elapsed_time(b)*1000/32)
                times.append(median(samples))
            for j in range(5):
                x.normal_()
                source.normal_()
                ids.copy_(torch.randn(24,256).topk(8).indices)
                if j==3:
                    x[0].zero_()
                    x[1].fill_(1.e-13)
                    x[2,:5]=torch.tensor((127.,.5,-.5,1.5,-1.5),device=x.device)
                if j==4:ids[:,0].fill_(-1)
                for g,_ in graphs:g.replay()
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
        values=run(54,'check_ep16.py')
        for b in (0,1):
            diff=[sum(v[b][0][j] for v in values) for j in range(3)]
            times=[median(v[b][1][j] for v in values) for j in range(2)]
            print('16 ranks',b,'errors',diff,'native/peer us',times)
        assert all(not any(v[b][0]) for v in values for b in (0,1))
        print('verified EP16')
