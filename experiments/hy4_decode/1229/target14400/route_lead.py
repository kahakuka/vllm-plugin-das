"""Test launching only the split-K up projection before the transposed router."""
from pathlib import Path
from statistics import median
from datetime import timedelta
import sys
import json
import numpy as np
import torch
import torch.distributed as dist
import peer25
from check_peer20 import compare
from fill_ep16 import fill_tokens
from lease import check
from vllm.model_executor.layers.quantization.compressed_tensors.triton_scaled_mm import triton_scaled_mm
from lightop.quant import per_token_quant_int8

def worker(rank,folder):
    torch.cuda.set_device(rank)
    torch.manual_seed(6100+rank)
    dist.init_process_group('gloo',init_method='file://'+str(folder/'group'),
                            world_size=16,rank=rank,timeout=timedelta(seconds=80))
    group=dist.group.WORLD
    cap=72
    peers=[peer25.PeerGroup(group) for _ in range(3)]
    stream=torch.cuda.Stream()
    aux=torch.cuda.Stream()
    results=[]
    with torch.cuda.stream(stream):
        temp=torch.empty((16,16*cap,6144),device='cuda',dtype=torch.bfloat16)
        source=torch.randn(16,6144,device='cuda',dtype=torch.bfloat16)
        def weight(n,k):
            return torch.randint(-127,128,(n,k),dtype=torch.int8,device='cuda'),torch.rand(n,1,device='cuda')/128
        gate_weight=torch.randn(6144,256,device='cuda')
        def try_scaled_mm(q,weight,scale,ws):
            if weight.shape[0]==4096:
                from shared_split72 import run
                return run(q,weight,scale,ws,64,64,128,2,2,16,4)
            return triton_scaled_mm(q,weight.t(),scale,ws,torch.bfloat16,None,32,64,128,use_heuristic=False)
        up,us=weight(4096,6144)
        down,ds=weight(6144,2048)
        for m in (36,):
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
            def launch(gate_only):
                aux.wait_stream(stream)
                with torch.cuda.stream(aux):
                    gate=shared_gate()
                    return gate if gate_only else shared_down(gate)
            def call(peer):
                if peer is peers[1]:
                    shared=launch(False)
                if peer is peers[2]:
                    gate=launch(True)
                logits=torch.mm(x.float(),gate_weight)
                pair,counts,pos,hook=peer.dispatch(x,ids,cap)
                if peer is peers[0]:
                    gate=shared_gate()
                hook()
                fill_tokens[(16*16*cap,)](source,temp,counts,16*cap,pair[0])
                out=torch.empty_like(x)
                hook=peer.combine(temp,ids,w,pos,out)
                if peer is not peers[0]:
                    stream.wait_stream(aux)
                if peer is not peers[1]:
                    shared=shared_down(gate)
                hook()
                return (pair,counts,out),shared,logits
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
                    assert orig[1].equal(test[1]) and orig[2].equal(test[2])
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
    for group in peers:group.close()
    dist.destroy_process_group()
    (folder/str(rank)).write_text(json.dumps(results))

if __name__=='__main__':
    if len(sys.argv)>1:
        worker(int(sys.argv[1]),Path(sys.argv[2]))
    else:
        from tune_narrow import run
        values=np.array(run(72,'route_lead.py'))
        print('verified 16 ranks, 77 layers, serial/front/up ms',np.median(values,axis=0).tolist())
