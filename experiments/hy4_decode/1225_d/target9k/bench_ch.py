from pathlib import Path
import os,sys,time
from lease import check
def worker(rank):
    from datetime import timedelta
    import torch, torch.distributed as dist
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl',init_method='tcp://127.0.0.1:29346',rank=rank,world_size=2,timeout=timedelta(seconds=18))
    stream=torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for proto in ['default',2,4,8,12,16,24,32]:
            check()
            if proto!='default':
                os.environ.update(NCCL_MIN_NCHANNELS=str(proto),NCCL_MAX_NCHANNELS=str(proto))
            group=dist.new_group([0,1],backend='nccl')
            for name in ['reduce_scatter','all_gather','index_gather','all_reduce']:
                count={'reduce_scatter':32*6144,'all_gather':16*6144,'index_gather':16*2048,'all_reduce':32*6144}[name]
                dtype=torch.int32 if name=='index_gather' else torch.bfloat16
                x=torch.full((count,),rank+1,dtype=dtype,device='cuda')
                y=x.new_empty(count//2 if name=='reduce_scatter' else (count if name=='all_reduce' else count*2))
                def run():
                    if name=='reduce_scatter':
                        dist.reduce_scatter_tensor(y,x,group=group)
                    elif name=='all_reduce':
                        y.copy_(x)
                        dist.all_reduce(y,group=group)
                    else:
                        dist.all_gather_into_tensor(y,x,group=group)
                for _ in range(6):run()
                g=torch.cuda.CUDAGraph()
                with torch.cuda.graph(g,stream=stream):
                    for _ in range(20):run()
                for i in range(3):
                    x.fill_(i+rank)
                    g.replay()
                    if 'gather' in name:
                        assert (y[:count]==i).all() and (y[count:]==i+1).all()
                    else:
                        assert (y==2*i+1).all()
                a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
                a.record()
                for _ in range(30):g.replay()
                b.record();b.synchronize()
                if rank==0:print(proto,name,round(a.elapsed_time(b)*1000/600,2),flush=True)
                del g
            dist.destroy_process_group(group)
    dist.destroy_process_group()
if __name__=='__main__':
    while not Path('runs/'+sys.argv[1]+'/done').exists():
        check()
        time.sleep(1)
    os.environ.update(HIP_VISIBLE_DEVICES='4,5',NCCL_SOCKET_IFNAME='roce01',OMP_NUM_THREADS='1')
    import torch.multiprocessing as mp
    mp.spawn(worker,nprocs=2)
