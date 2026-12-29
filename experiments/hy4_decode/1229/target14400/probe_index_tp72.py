"""Time identical TP2 graphs with BF16 all-gather and combined exchange."""
from datetime import timedelta
import os
from pathlib import Path
from statistics import median
import torch
import torch.distributed as dist

from lease import check


def run():
    check()
    gpu = int(os.environ['LOCAL_RANK'])
    rank = gpu % 2
    torch.cuda.set_device(gpu)
    torch.manual_seed(816+gpu)
    device = torch.device('cuda',gpu)
    name = Path(os.environ['TP_WORK']).resolve()/str(gpu//2)
    dist.init_process_group('gloo',init_method='file://'+str(name),rank=rank,world_size=2,
                            timeout=timedelta(seconds=90))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        from tp_index import PeerGroup as RowGroup
        from lightop.quant import per_token_quant_int8
        group=dist.new_group(backend="nccl")
        row_ipc = RowGroup(dist.group.WORLD)
        for rows in (30,27,33,24,36):
            check()
            x = torch.randn((rows,6144),device=device,dtype=torch.bfloat16)
            def baseline():
                y=x.new_empty((rows*2,6144))
                dist.all_gather_into_tensor(y,x,group=group)
                return y,*per_token_quant_int8(y)
            def candidate():
                return row_ipc.exchange(x)
            def compare(i):
                for a,b in zip(graphs[0][1],graphs[1][1]):
                    assert a.shape==b.shape and a.dtype==b.dtype and a.equal(b), (
                        rows,gpu,i,a.shape,b.shape,(a!=b).sum().item(),(a.float()-b).abs().max().item())
            graphs = []
            for op in (baseline,candidate):
                for _ in range(4):
                    assert op() is not None
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=stream):
                    for _ in range(11):
                        out = op()
                graphs.append((graph,out))
            for i in range(16):
                x.normal_()
                if i==1: x.zero_()
                if i==2: x.mul_(1e-13)
                if i==3: x.fill_(1.)
                if i==4:
                    x[0].zero_()
                    x[0,:6]=torch.tensor([127.,.5,-.5,1.5,-1.5,126.5],device=device)
                if i==5: x.fill_(-127.)
                for graph,out in graphs:
                    graph.replay()
                compare(i)
            times = [[],[]]
            a,b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            for i in range(20):
                j = i%2
                a.record()
                for _ in range(24):
                    graphs[j][0].replay()
                b.record()
                b.synchronize()
                times[j].append(a.elapsed_time(b)*1000/(11*24))
            compare(i)
            if rank==0:
                os.write(1, ('exact %d %d %.3f %.3f\n' % (gpu,rows,*map(median,times))).encode())
            # Release graph references before destroying the process group.
            stream.synchronize()
            del graph, graphs
    stream.synchronize()
    dist.barrier()
    row_ipc.close()
    dist.destroy_process_group()


if __name__=='__main__':
    run()
