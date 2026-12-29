"""Send BF16 once and quantize both halves at the receiver on index layers."""
from pathlib import Path
import subprocess

s=Path('tp_row.hip').read_text()
s=s.replace('Code data[72][N]; float scales[72];','Vec data[36][N];')
s=s[:s.index('__global__ void send_quant')] + """
__global__ void publish(const Vec* x,Mail* me,Mail* peer){
    int r=blockIdx.x,t=threadIdx.x;
    unsigned step=me->step[r]+1;
    #pragma unroll
    for(int j=0;j<3;j++)peer->slot[step&1].data[r][j*256+t]=x[r*N+j*256+t];
    __threadfence_system();
    __syncthreads();
    if(!t){
        me->step[r]=step;
        ((volatile Mail*)peer)->ready[r]=step;
    }
}
__global__ void collect(const Vec* x,int rank,int rows,Mail* me,Vec* full,Code* out,float* scales){
    int t=threadIdx.x,d=blockIdx.x,r=d%rows;
    const Vec* src=x+r*N;
    if(d/rows!=rank){
        unsigned step=me->step[r];
""" + s[s.index('    if(!threadIdx.x)'):s.index('    Slot& slot=me->slot')] + """
        src=me->slot[step&1].data[r];
    }
""" + s[s.index('    float peak=0;'):s.index('    __threadfence_system();')] + """
}
extern "C" int exchange(Mail* me,Mail* peer,int rank,int rows,const Vec* x,Vec* full,Code* q,float* s,hipStream_t stream){
    publish<<<rows,256,0,stream>>>(x,me,peer);
    collect<<<2*rows,256,0,stream>>>(x,rank,rows,me,full,q,s);
    return hipGetLastError();
}
"""
s=s.replace('data[j]=x[r*N+j*256+t];\n        #pragma','full[d*N+j*256+t]=data[j]=src[j*256+t];\n        #pragma')
s=s.replace('slot.scales[r]=','').replace('slot.data[r][j*256+t]=out','out')
Path('tp_index.hip').write_text(s)
p=Path('tp_row.py').read_text().replace('libtp_row.so','libtp_index.so')
p=p.replace('I,I,P,P,P,P]','I,I,P,P,P,P,P]').replace('        data=x.new_empty','        full=x.new_empty((2*m,6144))\n        data=x.new_empty')
p=p.replace('x.data_ptr(),data','x.data_ptr(),full.data_ptr(),data').replace('return data,scales','return full,data,scales')
Path('tp_index.py').write_text(p)
subprocess.run('hipcc -std=c++17 -O3 --offload-arch=gfx938 -fPIC -shared -x hip tp_index.hip -o libtp_index.so'.split(),check=True)
