from pathlib import Path
import subprocess
s=Path('peer32.hip').read_text()
s=s.replace('__global__ void reduce(Mail* me,const long* ids,const float* w,Vec* out){','template<bool ADD> __global__ void reduce(Mail* me,const long* ids,const float* w,Vec* out,const Vec* shared){')
s=s.replace('    out[r*V+i]=result;', '''    if constexpr(ADD){
        Vec term=shared[r*V+i];
        #pragma unroll
        for(int j=0;j<8;j++)
            result.x[j]=__float2bfloat16(float(term.x[j])+float(result.x[j]));
    }
    out[r*V+i]=result;''')
s=s.replace('reduce<<<rows*3,256,0,stream>>>(peers->p[rank],ids,w,out);','reduce<false><<<rows*3,256,0,stream>>>(peers->p[rank],ids,w,out,nullptr);')
s+='''
extern "C" int finish_shared(Peers* peers,int rank,int rows,const long* ids,const float* w,Vec* out,const Vec* shared,hipStream_t stream){
    reduce<true><<<rows*3,256,0,stream>>>(peers->p[rank],ids,w,out,shared);
    return hipGetLastError();
}
'''
assert s.count('if constexpr(ADD)')==1
Path('peer35.hip').write_text(s)
subprocess.run('hipcc -std=c++17 -O3 --offload-arch=gfx938 -fPIC -shared -x hip peer35.hip -o libpeer35.so'.split(),check=True)
def transport(s):
    s=s.replace('libpeer32.so','libpeer35.so').replace('lib.finish.argtypes=[P,I,I]+[P]*4','lib.finish.argtypes=[P,I,I]+[P]*4\n        lib.finish_shared.argtypes=[P,I,I]+[P]*5')
    assert s.count('        return recv\n')==1
    return s.replace('        return recv\n','''        def add_shared(shared):
            assert shared.shape==out.shape and shared.dtype==out.dtype and shared.device==out.device
            assert shared.is_contiguous() and shared.data_ptr()!=out.data_ptr()
            checked(self.lib.finish_shared(self.peers,self.rank,m,ids.data_ptr(),w.data_ptr(),out.data_ptr(),shared.data_ptr(),stream))
        recv.add_shared=add_shared
        return recv
''')
Path('peer35.py').write_text(transport(Path('peer32.py').read_text()))
s=Path('check_peer32.py').read_text().replace('peer32','peer35')
s=s.replace('            def native():','            shared=torch.randn_like(x)\n            def native():').replace('return pair,counts,out','return pair,counts,shared+out',1)
s=s.replace('peer.combine(temp,ids,w,pos,out)()', 'peer.combine(temp,ids,w,pos,out).add_shared(shared)').replace('                source.normal_()', '                shared.normal_()\n                source.normal_()')
assert '.add_shared(shared)' in s
Path('check_peer35.py').write_text(s)
