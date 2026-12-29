"""Compare the direct TP2 gather with distributed all_gather in eager and replay."""
from datetime import timedelta
from pathlib import Path
import tempfile
from types import SimpleNamespace
from lease import check


def worker(rank, init):
    check()
    import torch
    import torch.distributed as dist
    torch.cuda.set_device(rank)
    from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator
    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
    dist.init_process_group('gloo', init_method='file://' + init, rank=rank,
                            world_size=2, timeout=timedelta(seconds=90))
    comm = PyNcclCommunicator(dist.group.WORLD, rank)
    assert not comm.disabled
    tp = SimpleNamespace(world_size=2, unique_name='tp:0', pynccl_comm=comm)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for width, dtype in [(6144, torch.bfloat16), (2048, torch.int32)]:
            check()
            x = torch.empty((24,width), dtype=dtype, device='cuda')
            def fill(i):
                x.copy_(torch.arange(x.numel(), device='cuda').reshape_as(x) % 127 + 128*rank + i)
            def validate(y):
                expected = [torch.empty_like(x,device='cpu') for _ in range(2)]
                dist.all_gather(expected, x.cpu())
                assert torch.equal(torch.cat(expected), y.cpu())
            fill(0)
            validate(CudaCommunicator.all_gather(tp, x, 0))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                y = CudaCommunicator.all_gather(tp, x, 0)
            for i in range(1,5):
                fill(i)
                graph.replay()
                validate(y)
            if not rank:
                print('TP2 verified eager and 4 replays', width, dtype, flush=True)
            del graph
    comm.destroy()
    dist.destroy_process_group()


if __name__ == '__main__':
    check()
    import torch.multiprocessing as mp
    with tempfile.TemporaryDirectory() as root:
        mp.spawn(worker, args=(str(Path(root) / 'init'),), nprocs=2)
