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


def worker(rank, folder):
    from fill_narrow import fill
    cap = int(os.environ["EP_LIMIT"])
    import torch
    import torch.distributed as dist
    import deep_ep
    torch.cuda.set_device(rank)
    torch.manual_seed(762+rank)
    dist.init_process_group("gloo", init_method="file://"+str(folder/"group"),
                            world_size=16, rank=rank, timeout=timedelta(seconds=70))
    size = deep_ep.Buffer.get_low_latency_rdma_size_hint(cap,6144,16,256)
    buf = deep_ep.Buffer(dist.group.WORLD, 4096*1024**2, size, low_latency_mode=True,
                         num_qps_per_rank=16, explicitly_destroy=True)
    stream = torch.cuda.Stream()
    results = []
    with torch.cuda.stream(stream):
        x = torch.randn((24,6144),dtype=torch.bfloat16).cuda()
        source = torch.randn((16,6144),dtype=torch.bfloat16).cuda()
        output = torch.empty((16,16*cap,6144),device="cuda",dtype=torch.bfloat16)
        fill[(16*384,)](source, output, torch.zeros(16, device="cuda", dtype=torch.int32),16*cap)
        for bias in (0.,1.25):
            check()
            scores = torch.randn(24,256)
            scores[:,:16] += bias
            weights,ids = scores.topk(8)
            # The installed DeepEP 16-rank kernel requires torch::kInt64.
            ids = ids.cuda()
            weights = weights.softmax(1).cuda()

            def send():
                pair,counts,handle,_,hook = buf.low_latency_dispatch(
                    x,ids,weights,cap,256,quant_type=1,quant_group_size=0,return_recv_hook=True)
                hook()
                y = output
                fill[(16*384,)](source, y, counts,16*cap)
                out,_,hook = buf.low_latency_combine(
                    y, ids, weights, handle, zero_copy=False, return_recv_hook=True)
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
            if cap==48:
                from wire_ref import check_wire
                check_wire(x,ids,weights,source,values)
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
        if cap==48:
            from check_wire_edges import probe_edges
            probe_edges(buf,cap,rank)
    dist.barrier()
    buf.destroy()
    dist.destroy_process_group()
    (folder/str(rank)).write_text(json.dumps(results))


def run(cap,worker_script=__file__):
    check()
    with tempfile.TemporaryDirectory(dir="logs") as name:
        path = Path(name).resolve()
        env = dict(os.environ, EP_LIMIT=str(cap), DEEPEP_ENABLE_LL_LAYERED_OPT="0",
                   ROCSHMEM_IPC_MNVL="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        workers = []
        try:
            for r in range(16):
                workers.append(subprocess.Popen([sys.executable,worker_script,str(r),str(path)],env=env))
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
        if worker_script!=__file__:
            return values
        print('dispatch/combine cap',cap,'median us',[median(item[i][1] for item in values) for i in (0,1)])
        return [[a[0] for a in item] for item in values]


if __name__ == '__main__':
    if len(sys.argv)>1:
        worker(int(sys.argv[1]), Path(sys.argv[2]))
    else:
        ref=run(48)
        for cap in (24,32):
            assert run(cap)==ref
            print('verified cap', cap)
