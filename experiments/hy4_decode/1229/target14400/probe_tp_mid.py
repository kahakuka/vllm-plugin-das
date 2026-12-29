"""Time identical TP2 graphs with RCCL and AITER's uncached input staging."""
from datetime import timedelta
import os
from pathlib import Path
from statistics import median
import torch
import torch.distributed as dist

from lease import check


def run():
    from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce
    check()
    gpu = int(os.environ['LOCAL_RANK'])
    rank = gpu % 2
    torch.cuda.set_device(gpu)
    torch.manual_seed(816+gpu)
    device = torch.device('cuda',gpu)
    name = Path(os.environ['TP_WORK']).resolve()/str(gpu//2)
    dist.init_process_group('gloo',init_method='file://'+str(name),rank=rank,world_size=2,
                            timeout=timedelta(seconds=90))
    group = dist.new_group(backend='nccl')
    comm = CustomAllreduce(dist.group.WORLD,device,max_size=16*1024**2,
                           enable_register_for_capturing=False)
    assert not comm.disabled
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for kind,rows,width in [op for m in (54,60,66) for op in [('scatter',m,6144),('gather',m//2,6144),('index',m//2,2048)]]:
            check()
            rs = kind=='scatter'
            dtype = torch.int32 if kind=='index' else torch.bfloat16
            x = torch.ones((rows,width),device=device,dtype=dtype)
            def baseline():
                y = x.new_empty((rows//2 if rs else rows*2,width))
                if rs:
                    dist.reduce_scatter_tensor(y,x,group=group)
                else:
                    dist.all_gather_into_tensor(y,x,group=group)
                return y
            def candidate():
                if rs:
                    y = x.new_empty((rows//2,width))
                    assert comm.should_custom_rs(x)
                    comm.custom_reduce_scatter(x,y)
                    return y
                return comm.custom_all_gather(x)
            graphs = []
            for op in (baseline,candidate):
                for _ in range(4):
                    assert op() is not None
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=stream):
                    for _ in range(12):
                        out = op()
                graphs.append((graph,out))
            for i in range(16):
                if dtype==torch.int32:
                    x.random_(-1,123190)
                else:
                    x.normal_()
                for graph,out in graphs:
                    graph.replay()
                assert graphs[0][1].equal(graphs[1][1]), (kind,gpu,i)
            times = [[],[]]
            a,b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            for i in range(12):
                j = i%2
                a.record()
                for _ in range(24):
                    graphs[j][0].replay()
                b.record()
                b.synchronize()
                times[j].append(a.elapsed_time(b)*1000/(12*24))
            assert graphs[0][1].equal(graphs[1][1])
            if rank==0:
                print('exact',gpu,kind,rows,*[round(median(v),3) for v in times],flush=True)
            # Release captured RCCL references before destroying the process group.
            stream.synchronize()
            del graph, graphs
    stream.synchronize()
    dist.barrier()
    comm.close()
    dist.destroy_process_group()


if __name__=='__main__':
    run()
