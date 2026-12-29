"""Separate the wire launch and receive operations to overlap shared expert work."""
from pathlib import Path
import subprocess

s=Path("ep16.hip").read_text().replace("T=40","T=64")
s=s[:s.index('extern "C" int scatter')] + '''extern "C" int scatter(Peers* peers,int rank,int rows,const Vec* x,const long* ids,int* counts,hipStream_t stream){
    dispatch<<<rows,256,0,stream>>>(*peers,rank,x,ids);
    routes<<<16+rows*8,128,0,stream>>>(*peers,rank,rows,ids,counts);
    return hipGetLastError();
}
extern "C" int received(Peers* peers,int rank,int cap,Code* q,float* scales,int* counts,Route* pos,hipStream_t stream){
    sync_all<<<1,64,0,stream>>>(*peers,rank);
    unpack<<<R*T,256,0,stream>>>(peers->p[rank],rank,cap,q,scales,counts,pos);
    return hipGetLastError();
}
extern "C" int gather_ep(Peers* peers,const Vec* y,const Route* pos,hipStream_t stream){
    combine<<<R*T,256,0,stream>>>(*peers,y,pos);
    return hipGetLastError();
}
extern "C" int finish(Peers* peers,int rank,int rows,const long* ids,const float* w,Vec* out,hipStream_t stream){
    sync_all<<<1,64,0,stream>>>(*peers,rank);
    reduce<<<rows*6,128,0,stream>>>(peers->p[rank],ids,w,out);
    return hipGetLastError();
}
'''
Path('peer5.hip').write_text(s)
subprocess.run('hipcc -std=c++17 -O3 --offload-arch=gfx938 -fPIC -shared -x hip peer5.hip -o libpeer5.so'.split(),check=True)
s=Path('ep16.py').read_text().replace('libep16.so','libpeer5.so').replace('min(cap,40)','min(cap,64)').replace('16*40','16*64')
s=s.replace('[P,I,I,I]+[P]*7','[P,I,I]+[P]*4\n        lib.received.argtypes=[P,I,I]+[P]*5').replace('[P,I,I]+[P]*6','[P]*4\n        lib.finish.argtypes=[P,I,I]+[P]*4')
s=s[:s.index('        checked(self.lib.scatter')]+'''        stream=torch.cuda.current_stream().cuda_stream
        checked(self.lib.scatter(self.peers,self.rank,m,x.data_ptr(),ids.data_ptr(),count.data_ptr(),stream))
        def recv():
            checked(self.lib.received(self.peers,self.rank,16*cap,data.data_ptr(),scale.data_ptr(),
                                      count.data_ptr(),pos.data_ptr(),stream))
        return (data,scale),count,pos,recv

''' +s[s.index('    def combine'):]
s=s[:s.index('        checked(self.lib.gather_ep')]+'''        stream=torch.cuda.current_stream().cuda_stream
        checked(self.lib.gather_ep(self.peers,y.data_ptr(),pos.data_ptr(),stream))
        def recv():
            checked(self.lib.finish(self.peers,self.rank,m,ids.data_ptr(),w.data_ptr(),out.data_ptr(),stream))
        return recv
'''
compile(s,'peer5.py','exec')
Path('peer5.py').write_text(s)
s=Path('check_ep16.py').read_text().replace('from ep16','from peer5').replace('cap=54','cap=60').replace("run(54,'check_ep16.py')","run(60,'check_peer5.py')")
s=s.replace('pair,counts,pos=peer.dispatch(x,ids,cap)','pair,counts,pos,hook=peer.dispatch(x,ids,cap)\n                hook()')
s=s.replace('out=peer.combine(temp,ids,w,pos,torch.empty_like(x))','out=torch.empty_like(x)\n                peer.combine(temp,ids,w,pos,out)()')
s=s.replace('if bias:\n                    fill_tokens','fill_tokens').replace('                else:\n                    fill[(16*16*cap,)](source,temp,counts,16*cap)\n','')
s=s.replace('(3+rank*2,0.)','(1+rank*3,0.),(60,0.)').replace('for b in range(7)','for b in range(8)')
s=s.replace('if j==3:', 'if j==3 and m>=3:')
compile(s,'check_peer5.py','exec')
Path('check_peer5.py').write_text(s)
