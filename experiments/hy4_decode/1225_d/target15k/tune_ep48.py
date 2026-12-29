"""Run a standalone 16-rank transport comparison before launching the server."""
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
import time

from lease import check


def worker(rank, folder, split, direct):
    from fill_ep48 import fill
    import torch
    import torch.distributed as dist
    import deep_ep
    torch.cuda.set_device(rank)
    torch.manual_seed(762+rank)
    dist.init_process_group("gloo", init_method="file://"+str(folder/"group"),
                            world_size=16, rank=rank, timeout=timedelta(seconds=70))
    size = deep_ep.Buffer.get_low_latency_rdma_size_hint(48,6144,16,256)
    buf = deep_ep.Buffer(dist.group.WORLD, 4096*1024**2, size, low_latency_mode=True,
                         num_qps_per_rank=16, explicitly_destroy=True)
    stream = torch.cuda.Stream()
    results = []
    with torch.cuda.stream(stream):
        x = torch.randn((24,6144),device="cuda",dtype=torch.bfloat16)
        source = torch.randn((16,6144),device="cuda",dtype=torch.bfloat16)
        output = torch.empty((16,768,6144),device="cuda",dtype=torch.bfloat16)
        fill[(16*384,)](source, output, torch.zeros(16, device="cuda", dtype=torch.int32))
        if os.getenv('D_EP_SBO') == '1':
            from probe_overlap48 import measure
            results = measure(buf, x, output, stream)
        elif os.getenv('D_EP_LAYOUT') == '1':
            weights,ids = torch.randn(24,256).topk(8)
            ids,weights = ids.cuda(),weights.softmax(1).cuda()
            _,counts,handle,_,hook = buf.low_latency_dispatch(
                x,ids,weights,48,256,quant_type=1,quant_group_size=0,return_recv_hook=True)
            hook()
            y = buf.get_next_low_latency_combine_buffer(handle)
            results.append([list(y.shape),list(y.stride()),str(y.dtype),y.is_contiguous()])
            fill[(16*384,)](source, output, counts)
            _,_,hook = buf.low_latency_combine(output,ids,weights,handle,zero_copy=False,return_recv_hook=True)
            hook()
            stream.synchronize()
        for bias in (() if results else (0.,1.25)):
            check()
            scores = torch.randn(24,256)
            scores[:,:16] += bias
            weights,ids = scores.topk(8)
            # The installed DeepEP 16-rank kernel requires torch::kInt64.
            ids = ids.cuda()
            weights = weights.softmax(1).cuda()

            def send():
                pair,counts,handle,_,hook = buf.low_latency_dispatch(
                    x,ids,weights,48,256,quant_type=1,quant_group_size=0,return_recv_hook=split)
                if split:
                    hook()
                else:
                    assert hook is None
                y = buf.get_next_low_latency_combine_buffer(handle) if direct else output
                assert y.shape == output.shape and y.dtype == output.dtype and y.is_contiguous()
                fill[(16*384,)](source, y, counts)
                out,_,hook = buf.low_latency_combine(
                    y, ids, weights, handle, zero_copy=direct, return_recv_hook=True)
                hook()
                return pair,counts,out

            def digest(values):
                (q,s),c,out = values
                assert torch.isfinite(out).all()
                digest = hashlib.sha256()
                digest.update(out.contiguous().view(torch.uint8).cpu().numpy().tobytes())
                for i,n in enumerate(c.cpu().tolist()):
                    assert 0 <= n <= 384
                    digest.update(n.to_bytes(4,'little'))
                    if not n:
                        continue
                    a = q[i,:n].cpu().numpy()
                    b = s[i,:n].reshape(n,-1).cpu().numpy()
                    # Arrival order may differ. Compare all bytes of (q,scale) per expert.
                    for row in sorted(u.tobytes()+v.tobytes() for u,v in zip(a,b)):
                        digest.update(row)
                return digest.hexdigest()

            for _ in range(4):
                values = send()
            ref = digest(values)
            dist.barrier()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):
                for _ in range(4):
                    values = send()
            for _ in range(4):
                graph.replay()
            assert digest(values) == ref
            a,b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            times = []
            for _ in range(7):
                dist.barrier()
                a.record()
                for _ in range(12):
                    graph.replay()
                b.record()
                b.synchronize()
                times.append(a.elapsed_time(b)*1000/48)
            assert digest(values) == ref
            results.append([ref,round(median(times),3)])
    dist.barrier()
    buf.destroy()
    dist.destroy_process_group()
    (folder/str(rank)).write_text(json.dumps(results))


def run(split=True, direct=False):
    check()
    with tempfile.TemporaryDirectory(dir="logs") as name:
        path = Path(name).resolve()
        env = dict(os.environ, DEEPEP_ENABLE_LL_LAYERED_OPT="0",
                   ROCSHMEM_IPC_MNVL="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        workers = []
        try:
            for r in range(16):
                workers.append(subprocess.Popen([sys.executable,__file__,str(r),str(path),str(int(split)),str(int(direct))],env=env))
            end = time.monotonic()+140
            while any(p.poll() is None for p in workers):
                check()
                if any(p.poll() not in (0,None) for p in workers):
                    raise RuntimeError('EP test worker failed')
                if time.monotonic() > end:
                    raise TimeoutError('EP test timeout')
                time.sleep(.5)
            assert all(p.returncode == 0 for p in workers)
        finally:
            for p in workers:
                if p.poll() is None:
                    p.kill()
            for p in workers:
                p.wait()
        values = [json.loads((path/str(r)).read_text()) for r in range(16)]
        if os.getenv('D_EP_LAYOUT') == '1':
            assert all(v == values[0] for v in values)
            print('16 ranks, shape stride dtype contiguous', values[0])
            return
        if os.getenv('D_EP_SBO') == '1':
            for i in (0,1):
                print('distribution', i, 'serial/3/6/12 median us',
                      [median(item[i][j] for item in values) for j in range(4)])
            return
        print('direct',direct,'split',split,'median us',[median(item[i][1] for item in values) for i in (0,1)])
        return [[a[0] for a in item] for item in values]


if __name__ == '__main__':
    if len(sys.argv)>1:
        worker(int(sys.argv[1]), Path(sys.argv[2]), bool(int(sys.argv[3])), bool(int(sys.argv[4])))
    elif os.getenv('D_EP_SBO') == '1':
        assert 'verified signal48' in Path('logs/check_signal48.log').read_text()
        run()
    elif os.getenv('D_EP_LAYOUT') == '1':
        run()
    else:
        ref = run()
        assert run(False) == ref, 'single dispatch differs from default'
        print('verified single dispatch')
        assert run(direct=True) == ref, 'direct combine differs from default'
        print('verified direct combine')
