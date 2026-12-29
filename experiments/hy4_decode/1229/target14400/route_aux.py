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
from check_peer14 import compare
from fill_ep16 import fill_tokens
from lease import check
from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm
from lightop.quant import per_token_quant_int8

def worker(rank,folder):
    torch.cuda.set_device(rank)
    torch.manual_seed(6100+rank)
    dist.init_process_group('gloo',init_method='file://'+str(folder/'group'),
                            world_size=16,rank=rank,timeout=timedelta(seconds=80))
    group=dist.group.WORLD
    cap=66
    size=deep_ep.Buffer.get_low_latency_rdma_size_hint(cap,6144,16,256)
    buf=deep_ep.Buffer(group,4096*1024**2,size,low_latency_mode=True,num_qps_per_rank=16,explicitly_destroy=True)
    peers=[None,peer14.PeerGroup(group),peer14.PeerGroup(group)]
    stream=torch.cuda.Stream()
    aux=torch.cuda.Stream()
    results=[]
    with torch.cuda.stream(stream):
        temp=torch.empty((16,16*cap,6144),device='cuda',dtype=torch.bfloat16)
        source=torch.randn(16,6144,device='cuda',dtype=torch.bfloat16)
        def weight(n,k):
            return torch.randint(-127,128,(n,k),dtype=torch.int8,device='cuda'),torch.rand(n,1,device='cuda')/128
        up,us=weight(4096,6144)
        down,ds=weight(6144,2048)
        for m in (30,33):
            routes=torch.from_numpy(np.load(f'route{m}.npy')[:,rank].copy()).cuda()
            ids=routes[0].clone()
            x=torch.randn(m,6144,dtype=torch.bfloat16,device='cuda')
            w=torch.randn(m,8,device='cuda').softmax(1)
            def shared_gate():
                q,scale=per_token_quant_int8(x)
                return try_scaled_mm(q,up,scale,us)
            def shared_down(gate):
                a,b=gate.chunk(2,-1)
                q,scale=per_token_quant_int8(torch.nn.functional.silu(a)*b)
                return try_scaled_mm(q,down,scale,ds)
            def call(peer):
                overlap=peer is peers[2]
                if overlap:
                    aux.wait_stream(stream)
                    with torch.cuda.stream(aux):
                        shared=shared_down(shared_gate())
                if peer:
                    pair,counts,pos,hook=peer.dispatch(x,ids,cap)
                else:
                    pair,counts,pos,_,hook=buf.low_latency_dispatch(
                        x,ids,w,cap,256,quant_type=1,quant_group_size=0,return_recv_hook=True)
                if not overlap:
                    gate=shared_gate()
                hook()
                fill_tokens[(16*16*cap,)](source,temp,counts,16*cap,pair[0])
                if peer:
                    out=torch.empty_like(x)
                    hook=peer.combine(temp,ids,w,pos,out)
                else:
                    out,_,hook=buf.low_latency_combine(temp,ids,w,pos,return_recv_hook=True)
                if not overlap:
                    shared=shared_down(gate)
                hook()
                if overlap:
                    stream.wait_stream(aux)
                return (pair,counts,out),shared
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
                    orig,test=graphs[0][1],graphs[j][1]
                    assert orig[1].equal(test[1])
                    d=compare(orig[0],test[0])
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
        values=np.array(run(66,'route_aux.py'))
        print('verified 16 ranks, 154 layers, native/peer14/aux14 ms',np.median(values,axis=0).tolist())
