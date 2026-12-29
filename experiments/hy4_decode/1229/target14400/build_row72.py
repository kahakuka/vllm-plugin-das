"""Notify each TP peer row on completion and compare against the accepted IPC path."""
from pathlib import Path
import subprocess

s=Path('tp_quant.hip').read_text().replace('unsigned step, ready;', 'unsigned step[36], ready[36];')
s=s.replace('Slot& slot=peer->slot[me->step&1];','unsigned step=me->step[r]+1;\n    Slot& slot=peer->slot[step&1];')
s=s[:s.index('\n}\n__global__ void barrier_tp')] + """
    __threadfence_system();
    __syncthreads();
    if(!t){
        me->step[r]=step;
        ((volatile Mail*)peer)->ready[r]=step;
    }
    return;
}
__global__ void receive_quant(Mail* me,int offset,uint4* q,float* scales){
    int r=blockIdx.x/3,row=offset+r,t=blockIdx.x%3*128+threadIdx.x;
    unsigned step=me->step[r];
    if(!threadIdx.x){
        unsigned long long start=__builtin_amdgcn_s_memrealtime();
        while(((volatile Mail*)me)->ready[r]<step){
            unsigned long long now=__builtin_amdgcn_s_memrealtime();
            if(now>=start && now-start>200000000ull)__builtin_trap();
        }
    }
    __syncthreads();
    Slot& slot=me->slot[step&1];
""" + s[s.index('    if(!t)scales[row]'):]
s=s.replace('    barrier_tp<<<1,64,0,stream>>>(me,peer);\n','')
# Fixed source-relative offsets keep alternating mailboxes disjoint across batch sizes.
s=s.replace('slot.scales[d]', 'slot.scales[r]').replace('slot.data[d]', 'slot.data[r]')
s=s.replace('slot.scales[row]', 'slot.scales[r]').replace('slot.data[row]', 'slot.data[r]')
Path('tp_row.hip').write_text(s)
Path('tp_row.py').write_text(Path('tp_quant.py').read_text().replace('libtp_quant.so','libtp_row.so'))
subprocess.run('hipcc -std=c++17 -O3 --offload-arch=gfx938 -fPIC -shared -x hip tp_row.hip -o libtp_row.so'.split(),check=True)
