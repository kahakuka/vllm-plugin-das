"""Keep the full 72-row EP16 capacity while issuing half as many receiver blocks."""
from pathlib import Path
import subprocess
s=Path('peer20.hip').read_text()
def edit(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
edit('    Route route[R*T];','    int active[R];\n    Route route[R*T];')
edit('    for(int i=t;i<T*8;i+=blockDim.x){','''    if(!t) peers.p[blockIdx.x]->active[rank]=rows;
    for(int i=t;i<rows*8;i+=blockDim.x){''')
edit('i<rows*8?(int)ids[i]:-1;', '(int)ids[i];')
edit('    int r=blockIdx.x,i=threadIdx.x;\n    if(i==0) wait_for(me,r/T);\n    __syncthreads();','''    int src=blockIdx.x%R, i=threadIdx.x;
    if(i==0) wait_for(me,src);
    __syncthreads();
    int rows=me->active[src];
    for(int row=blockIdx.x/R;row<rows;row+=T/2){
    int r=src*T+row;''')
edit('    if(!mask) return;','    if(!mask) continue;')
edit('}\n__global__ void combine(Peers peers,const Vec* y,const Route* pos){\n    int r=(blockIdx.x%R)*T+blockIdx.x/R,i=threadIdx.x;', '''    }
}
__global__ void combine(Peers peers,int rank,const Vec* y,const Route* pos){
    int src=blockIdx.x%R, i=threadIdx.x;
    int rows=peers.p[rank]->active[src];
    for(int row=blockIdx.x/R;row<rows;row+=T/2){
    int r=src*T+row;''')
edit('}\n__global__ void reduce(', '    }\n}\n__global__ void reduce(')
for name in ('unpack','combine'):
    edit(name+'<<<R*T,',name+'<<<R*T/2,')
edit('(*peers,y,pos);','(*peers,rank,y,pos);')
for i in range(2):
    a=s.index('    int r=src*T+row;',0 if i==0 else s.index('void combine('))
    b=s.index('\n    }\n}',a)
    assert s[a:b].endswith('    return;')
    s=s[:b-len('\n    return;')]+s[b:]
    b-=len('\n    return;')
    s=s[:a]+'\n'.join('    '+l if not l.startswith('#') else l for l in s[a:b].split('\n'))+s[b:]
Path('peer21.hip').write_text(s)
for name in ['peer20.py','check_peer20.py','route20.py']:
    code=Path(name).read_text().replace('peer20','peer21').replace('route20','route21')
    if name=='route20.py':
        code=code.replace('peer16','peer20').replace('cap=66','cap=72').replace('run(66,','run(72,')
        code=code.replace('(30,33):','(30,33,36):').replace('154 layers','231 layers')
    p=Path(name.replace('20','21'))
    compile(code,str(p),'exec')
    p.write_text(code)
subprocess.run('hipcc -std=c++17 -O3 --offload-arch=gfx938 -fPIC -shared -x hip peer21.hip -o libpeer21.so'.split(),check=True)
