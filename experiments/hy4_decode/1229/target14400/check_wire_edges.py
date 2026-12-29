"""Inspect endpoint scale and rounding on native DeepEP in isolation."""
def probe_edges(buf,cap,rank):
    import torch
    x=torch.zeros(24,6144,device='cuda',dtype=torch.bfloat16)
    ids=torch.full((24,8),-1,device='cuda',dtype=torch.long)
    w=torch.zeros_like(ids,dtype=torch.float32)
    if rank==0:
        ids[:10,0]=torch.arange(10,device='cuda')
        w[:10,0]=1.
        x[:10,0]=torch.tensor([0,1.e-13,1.e-9,1.e-5,1.e-4,1.,2.,3.625,3.75,127.],device='cuda')
        x[9,1:7]=torch.tensor([.5,-.5,1.5,-1.5,2.5,-2.5],device='cuda')
    pair,c,h,_,hook=buf.low_latency_dispatch(x,ids,w,cap,256,quant_type=1,quant_group_size=0,return_recv_hook=True)
    hook()
    y=torch.zeros((16,16*cap,6144),device='cuda',dtype=torch.bfloat16)
    _,_,hook=buf.low_latency_combine(y,ids,w,h,return_recv_hook=True)
    hook()
    if rank==0:
        q,s=pair
        print('edge scales',s[:10,0].flatten().tolist(),flush=True)
        print('edge codes',q[:10,0,0].tolist(),'ties',q[9,0,1:7].tolist(),flush=True)
