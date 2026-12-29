"""Test two split transports with each layer's measured expert counts and randomized source assignment."""
from pathlib import Path
from statistics import median
from datetime import timedelta
import sys
import json
import numpy as np
import torch
import torch.distributed as dist
import deep_ep
import peer14
import peer16
from check_peer16 import compare
from fill_ep16 import fill_tokens
from lease import check

def worker(rank,folder):
    torch.cuda.set_device(rank)
    torch.manual_seed(6100+rank)
    dist.init_process_group('gloo',init_method='file://'+str(folder/'group'),
                            world_size=16,rank=rank,timeout=timedelta(seconds=80))
    group=dist.group.WORLD
    cap=66
    size=deep_ep.Buffer.get_low_latency_rdma_size_hint(cap,6144,16,256)
    buf=deep_ep.Buffer(group,4096*1024**2,size,low_latency_mode=True,num_qps_per_rank=16,explicitly_destroy=True)
    peers=[None,peer14.PeerGroup(group),peer16.PeerGroup(group)]
    stream=torch.cuda.Stream()
    results=[]
    with torch.cuda.stream(stream):
        temp=torch.empty((16,16*cap,6144),device='cuda',dtype=torch.bfloat16)
        source=torch.randn(16,6144,device='cuda',dtype=torch.bfloat16)
        for m in (30,33):
            routes=torch.from_numpy(np.load(f'route{m}.npy')[:,rank].copy()).cuda()
            ids=routes[0].clone()
            x=torch.randn(m,6144,dtype=torch.bfloat16,device='cuda')
            w=torch.randn(m,8,device='cuda').softmax(1)
            def call(peer):
                if peer:
                    pair,counts,pos,hook=peer.dispatch(x,ids,cap)
                else:
                    pair,counts,pos,_,hook=buf.low_latency_dispatch(
                        x,ids,w,cap,256,quant_type=1,quant_group_size=0,return_recv_hook=True)
                hook()
                fill_tokens[(16*16*cap,)](source,temp,counts,16*cap,pair[0])
                if peer:
                    out=torch.empty_like(x)
                    hook=peer.combine(temp,ids,w,pos,out)
                else:
                    out,_,hook=buf.low_latency_combine(temp,ids,w,pos,return_recv_hook=True)
                hook()
                return pair,counts,out
            graphs=[]
            for peer in peers:
                call(peer)
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=stream):
                    out=call(peer)
                graphs.append((graph,out))
            for i,row in enumerate(routes):
                x.normal_()
                ids.copy_(row)
                for g,_ in graphs:g.replay()
                for j in (1,2):
                    d=compare(graphs[0][1],graphs[j][1])
                    assert not any(d),(rank,m,i,j,d)
            samples=[[],[],[]]
            a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
            for repeat in range(9):
                for t in range(3):
                    j=(t+repeat)%3
                    g=graphs[j][0]
                    dist.barrier()
                    a.record()
                    for row in routes:
                        ids.copy_(row)
                        g.replay()
                    b.record()
                    b.synchronize()
                    samples[j].append(a.elapsed_time(b))
            results.append(list(map(median,samples)))
            if rank==0:print('77 layers',m,results[-1],flush=True)
            check()
    for group in peers[1:]:group.close()
    buf.destroy()
    dist.destroy_process_group()
    (folder/str(rank)).write_text(json.dumps(results))

if __name__=='__main__':
    if len(sys.argv)>1:
        worker(int(sys.argv[1]),Path(sys.argv[2]))
    else:
        from tune_narrow import run
        values=np.array(run(66,'route16.py'))
        print('verified 16 ranks, 154 layers, native/peer14/peer16 ms',np.median(values,axis=0).tolist())
