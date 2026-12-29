"""Check native wire arithmetic independent of the routing order."""
import torch

def check_wire(x,ids,weights,source,values):
    import torch.distributed as dist
    (q,s),counts,out=values
    def gather(t):
        seq=[torch.empty_like(t,device='cpu') for _ in range(16)]
        dist.all_gather(seq,t.cpu())
        return torch.cat(seq).cuda()
    all_x=gather(x)
    all_ids=gather(ids)
    all_y=gather(source)
    y=all_y[ids].float()
    w=weights[:,:,None]
    v=torch.zeros_like(y[:,0])
    u=v.clone()
    for j in range(8):
        v=torch.addcmul(v,y[:,j],w[:,j])
        u=u+y[:,j]*w[:,j]
    if dist.get_rank()==0:
        print('combine different fma/sep/sum',*[int((t.bfloat16()!=out).sum()) for t in [v,u,(y*w).sum(1)]],flush=True)
        peak=all_x.float().abs().amax(1)
        low=0
        ecode=[0]*12
        escale=[0]*4
        for i,n in enumerate(counts.tolist()):
            if not n: continue
            ix=torch.where(all_ids==i)[0]
            assert len(ix)==n
            a=q[i,:n]
            b=s[i,:n].reshape(n,1)
            # Match by the first few codes, independent of rounding at half-integers.
            data=all_x[ix].float()
            loc=(a[:,:16].float()[:,None]*b[:,None]-data[:,:16]).abs().sum(-1).argmin(1)
            assert len(loc.unique())==n
            p=peak[ix[loc],None]
            data=data[loc]
            for j,scale in enumerate([p/127.,p*(1./127.),(127./p).reciprocal(),(127.*p.reciprocal()).reciprocal()]):
                escale[j]+=int((scale!=b).sum())
            for j,z in enumerate([data*(127./p),data/b,data*(1./b),data*127./p,data*(127.*p.reciprocal()),data/p*127.]):
                ecode[j]+=int((z.round().to(torch.int8)!=a).sum())
                rounded=(z.abs().double()+0.5).floor()*z.sign()
                ecode[6+j]+=int((rounded.to(torch.int8)!=a).sum())
            low+=n
        print('native rows',low,'scales error',escale,'quant errors',ecode,flush=True)
    dist.barrier()
