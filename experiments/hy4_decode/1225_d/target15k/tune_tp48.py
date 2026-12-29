"""Compare TP2 collectives in captured graphs before the server starts."""
from datetime import timedelta
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile

from lease import check


def worker(rank, path):
    import torch
    import torch.distributed as dist
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', init_method='file://' + path, rank=rank,
                            world_size=2, timeout=timedelta(seconds=45))
    stream = torch.cuda.Stream()
    result = {}
    with torch.cuda.stream(stream):
        for name in ('scatter', 'gather', 'index'):
            check()
            count = {'scatter':48*6144, 'gather':24*6144, 'index':24*2048}[name]
            dtype = torch.int32 if name == 'index' else torch.bfloat16
            x = torch.full((count,), rank + 1, dtype=dtype, device='cuda')
            y = x.new_empty(count//2 if name=='scatter' else count*2)
            def op():
                if name=='scatter':
                    dist.reduce_scatter_tensor(y, x)
                else:
                    dist.all_gather_into_tensor(y, x)
            for _ in range(6):
                op()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                for _ in range(20):
                    op()
            for i in range(3):
                x.fill_(i + rank)
                graph.replay()
                if name == 'scatter':
                    assert (y == 2*i+1).all()
                else:
                    assert (y[:count] == i).all() and (y[count:] == i+1).all()
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            times = []
            for _ in range(5):
                a.record()
                for _ in range(20):
                    graph.replay()
                b.record()
                b.synchronize()
                times.append(a.elapsed_time(b)*1000/400)
            result[name] = round(median(times), 3)
            del graph
    dist.destroy_process_group()
    if rank == 0:
        Path(path+'.json').write_text(json.dumps(result))


def compare():
    channels_to_test = (0, 32, 48, 64) if os.getenv("D_TUNE_TP48") == "wide" else (0, 2, 4, 8)
    if os.getenv('D_TUNE_TP48') == 'proto':
        channels_to_test = (0, 'LL', 'LL128', 'Simple')
    values = {n:[] for n in channels_to_test}
    with tempfile.TemporaryDirectory() as folder:
        for phase in (0, 1):
            check()
            jobs, runs = [], []
            for pair in range(8):
                channels = list(values)[(pair + phase) % 4]
                env = dict(os.environ, HIP_VISIBLE_DEVICES=f'{2*pair},{2*pair+1}')
                if isinstance(channels, str):
                    env['NCCL_PROTO'] = channels
                elif channels:
                    env.update(NCCL_MIN_NCHANNELS=str(channels), NCCL_MAX_NCHANNELS=str(channels))
                path = f'{folder}/r{phase}_{pair}'
                for rank in (0,1):
                    jobs.append(subprocess.Popen([sys.executable, __file__, str(rank), path], env=env))
                runs.append((pair, channels, path))
            try:
                codes = [p.wait(timeout=110) for p in jobs]
            finally:
                for p in jobs:
                    if p.poll() is None:
                        p.kill()
                        p.wait()
            assert not any(codes), codes
            for pair, channels, path in runs:
                times = json.loads(Path(path+'.json').read_text())
                cost = (times['scatter']+times['gather'])*77 + times['index']*20
                values[channels].append(cost)
                print('pair',pair,'channels',channels,times,'estimated_us',round(cost,2))
    for n, costs in values.items():
        print('channels',n,'median_us',round(median(costs),2),'worst_us',round(max(costs),2))


if __name__ == '__main__':
    check()
    if len(sys.argv) == 1:
        compare()
    else:
        worker(int(sys.argv[1]), sys.argv[2])
