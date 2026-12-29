"""Compare serial HIPC and DeepEP against signalled combine on 16 ranks."""
from statistics import median

from lease import check


def measure(buf, x, d, stream):
    import torch
    import torch.distributed as dist
    from deepgemm import m_grouped_w4a8_gemm_nt_masked_hipc as gemm

    cfg = dict(MODE=1322, PERSISTENT_MULTIPLIER=6)
    aux = torch.cuda.Stream()
    signal = torch.zeros(16*12, device='cuda', dtype=torch.int32)
    # Arrival order within an expert varies. Use the same activation on that
    # expert's rows, and change it between replays to detect stale transfers.
    tokens = torch.randint(-127,128,(16,1,2048),dtype=torch.int8,device='cuda')
    data = tokens.expand(16,768,2048).contiguous()
    scale = torch.full((16,768,1),0.005,device='cuda')
    b = (torch.randint(-127,128,(16,6144,1024),device='cuda',dtype=torch.int8),
         torch.rand(16,6144,1,device='cuda')/100)
    stats = []
    for bias in (0., 1.25):
        check()
        scores = torch.randn(24,256)
        scores[:,:16] += bias
        weights, ids = scores.topk(8)
        ids, weights = ids.cuda(), weights.softmax(1).cuda()

        def step(sms):
            _, counts, handle, _, hook = buf.low_latency_dispatch(
                x, ids, weights, 48, 256, quant_type=1, quant_group_size=0, return_recv_hook=True)
            hook()
            kw = {}
            if sms:
                signal.zero_()
                aux.wait_stream(stream)
                with torch.cuda.stream(aux):
                    block, limit = gemm((data,scale),b,d,counts,16,config=cfg,
                                        enable_overlap=True,signal=signal)
                kw.update(packed_recv_count=counts, comp_signal=signal, block_m=64,
                          threshold=limit*(64//block), num_sms=sms)
            else:
                gemm((data,scale),b,d,counts,16,config=cfg)
            out,_,hook = buf.low_latency_combine(
                d,ids,weights,handle,return_recv_hook=True,zero_copy=False,**kw)
            hook()
            if sms:
                stream.wait_stream(aux)
            return out

        refs = []
        for v in (.005, .006, -.003, .002):
            scale.fill_(v)
            refs.append(step(0).clone())
        assert all(torch.isfinite(t).all() for t in refs)
        times = []
        for sms in (0, 3, 6, 12):
            check()
            dist.barrier()
            for _ in range(3):
                out = step(sms)
            assert out.equal(refs[-1]), ('eager',sms)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):
                for _ in range(2):
                    out = step(sms)
            for v,ref in zip((.005,.006,-.003,.002),refs):
                scale.fill_(v)
                graph.replay()
                assert out.equal(ref), ('graph',sms,v)
            a,b_end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            samples = []
            for _ in range(7):
                dist.barrier()
                a.record()
                for _ in range(20):
                    graph.replay()
                b_end.record()
                b_end.synchronize()
                samples.append(a.elapsed_time(b_end)*1000/40)
            assert out.equal(refs[-1])
            times.append(round(median(samples),3))
            if dist.get_rank()==0:
                print('exact',bias,sms,times[-1],flush=True)
            del graph
        stats.append(times)
    return stats
