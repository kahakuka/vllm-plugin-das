"""Publish EP16 completion before shared expert work and wait at the receive hook."""
from pathlib import Path
import subprocess

s=Path('peer16.hip').read_text()
a=s.index('__global__ void sync_all')
b=s.index('__global__ void routes',a)
s=s[:a]+"""__global__ void notify_all(Peers peers,int rank){
    int j=threadIdx.x;
    Mail* me=peers.p[rank];
    unsigned int step=me->step+1;
    __syncthreads();
    if(j<R){
        volatile unsigned int* send=peers.p[j]->signals;
        send[rank]=step;
        __threadfence_system();
    }
    if(j==0) me->step=step;
    return;
}

__device__ void wait_for(Mail* me,int j){
    const volatile unsigned int* recv=me->signals;
    unsigned int step=me->step;
    auto start=clock64();
    while(recv[j]<step){
        if(clock64()-start>10000000000ull) __builtin_trap();
    }
}

"""+s[b:]
s=s.replace('    int idx=-1;', '''    if(i==0) wait_for(me,r/T);
    __syncthreads();
    int idx=-1;''')
s=s.replace('    float acc[8]={};','''    if(threadIdx.x<R) wait_for(me,threadIdx.x);
    __syncthreads();
    float acc[8]={};''')
s=s.replace('    sync_all<<<1,64,0,stream>>>(*peers,rank);\n','')
s=s.replace('rows,ids,counts);','rows,ids,counts);\n    notify_all<<<1,64,0,stream>>>(*peers,rank);')
s=s.replace('gather_ep(Peers* peers,const','gather_ep(Peers* peers,int rank,const')
s=s.replace('(*peers,y,pos);','(*peers,y,pos);\n    notify_all<<<1,64,0,stream>>>(*peers,rank);')
assert 'sync_all' not in s and s.count('notify_all<<<')==2 and s.count('wait_for(')==3
Path('peer19.hip').write_text(s)
for f in ('peer16.py','check_peer16.py'):
    src=Path(f).read_text().replace('peer16','peer19')
    if f=='peer16.py':
        src=src.replace('lib.gather_ep.argtypes=[P]*4','lib.gather_ep.argtypes=[P,I]+[P]*3')
        src=src.replace('self.lib.gather_ep(self.peers,y','self.lib.gather_ep(self.peers,self.rank,y')
        assert src.count('gather_ep(self.peers,self.rank,')==1
    compile(src,f,'exec')
    Path(f.replace('16','19')).write_text(src)
s=Path('route_aux.py').read_text().replace('peer14','peer16').replace('route_aux','route19')
s=s.replace('import peer16','import peer16,peer19').replace('peer16.PeerGroup(group)]','peer19.PeerGroup(group)]')
a=s.index('                overlap=')
b=s.index('                if peer:',a)
s=s[:a]+s[b:]
s=s.replace('                if not overlap:\n                    ','                ')
s=s.replace('                if overlap:\n                    stream.wait_stream(aux)\n','')
s=s.replace('    aux=torch.cuda.Stream()\n','').replace('aux14 ms','peer19 ms')
assert 'overlap' not in s and 'peer19.PeerGroup' in s
compile(s,'route19.py','exec')
Path('route19.py').write_text(s)
subprocess.run('hipcc -std=c++17 -O3 --offload-arch=gfx938 -fPIC -shared -x hip peer19.hip -o libpeer19.so'.split(),check=True)
