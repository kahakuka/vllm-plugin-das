"""Overlap TP2 receive readiness with the BF16 shard reduction using one counter per packet."""
from pathlib import Path
import subprocess
s=Path('tp_quant.hip').read_text()
s=s[:s.index('struct alignas(8) Code')]+'''constexpr int N=768, B=128, C=36*N/B;
struct Mail {
    Vec data[2][36*N];
    unsigned step[C], ready[C];
};
'''+s[s.index('extern "C" int allocate'):s.index('__global__ void send_quant')]+'''
__global__ void send_shard(const Vec* x,Mail* me,Mail* peer){
    int block=blockIdx.x,i=block*B+threadIdx.x;
    unsigned step=me->step[block]+1;
    peer->data[step&1][i]=x[i];
    __threadfence_system();
    __syncthreads();
    if(!threadIdx.x){
        me->step[block]=step;
        ((volatile Mail*)peer)->ready[block]=step;
    }
    return;
}
__global__ void sum_shard(const Vec* local,Mail* me,Vec* out){
    int block=blockIdx.x,i=block*B+threadIdx.x;
    unsigned step=me->step[block];
    Vec x=local[i];
    if(!threadIdx.x){
        unsigned long long start=__builtin_amdgcn_s_memrealtime();
        while(((volatile Mail*)me)->ready[block]<step){
            unsigned long long now=__builtin_amdgcn_s_memrealtime();
            if(now>=start && now-start>200000000ull)__builtin_trap();
        }
    }
    __syncthreads();
    Vec y=me->data[step&1][i],z;
    #pragma unroll
    for(int j=0;j<8;j++) z.x[j]=__float2bfloat16(float(x.x[j])+float(y.x[j]));
    out[i]=z;
    return;
}
extern "C" int exchange(Mail* me,Mail* peer,int rank,int m,const Vec* x,Vec* out,hipStream_t stream){
    send_shard<<<m*N/B,B,0,stream>>>(x+(1-rank)*m*N,me,peer);
    sum_shard<<<m*N/B,B,0,stream>>>(x+rank*m*N,me,out);
    return hipGetLastError();
}
'''
Path('tp_scatter.hip').write_text(s)
src=Path('tp_quant.py').read_text().replace('libtp_quant','libtp_scatter').replace('[P,P,I,I,P,P,P,P]','[P,P,I,I,P,P,P]')
src=src[:src.index('        m=x.shape[0]')]+'''        m=x.shape[0]//2
        assert x.shape==(2*m,6144) and 0<m<=36 and x.is_contiguous()
        assert x.is_cuda and x.dtype==torch.bfloat16 and x.data_ptr()%16==0
        data=x.new_empty((m,6144))
        checked(self.lib.exchange(self.peers[self.rank],self.peers[1-self.rank],
                                  self.rank,m,x.data_ptr(),data.data_ptr(),
                                  torch.cuda.current_stream().cuda_stream))
        return data
'''
compile(src,'tp_scatter.py','exec')
Path('tp_scatter.py').write_text(src)
s=Path('probe_tp_quant.py').read_text().replace('AITER + LightOp and fused quantized exchange','AITER and direct BF16 reduce-scatter')
s=s.replace('        from lightop.quant import per_token_quant_int8\n','').replace('from tp_quant','from tp_scatter').replace('torch.randn((rows,6144)','torch.randn((2*rows,6144)')
s=s.replace('return per_token_quant_int8(comm.custom_all_gather(x))','''out=x.new_empty((rows,6144))
                comm.custom_reduce_scatter(x,out,dim=0)
                return (out,)''').replace('return ipc.exchange(x)','return (ipc.exchange(x),)')
assert 'custom_reduce_scatter' in s
s=s.replace('            def baseline():','            assert comm.should_custom_rs(x,0)\n            def baseline():')
compile(s,'probe_tp_scatter.py','exec')
Path('probe_tp_scatter.py').write_text(s)
subprocess.run('hipcc -std=c++17 -O3 --offload-arch=gfx938 -fPIC -shared -x hip tp_scatter.hip -o libtp_scatter.so'.split(),check=True)
