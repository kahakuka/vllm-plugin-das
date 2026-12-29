"""One quantization per source row, one wave per unique destination, no global staging."""
import subprocess
from pathlib import Path

for n,width in [(25,256),(26,384),(27,768)]:
    s=Path('peer21.hip').read_text()
    s=s[:s.index('    alignas(16) Code local')]+s[s.index('};',s.index('    alignas(16) Code local')):]
    a=s.index('__global__ void routes(')
    b=s.index('    Vec data[3];',a)
    kernel='''__global__ void send(Peers peers,int rank,int rows,const Vec* x,const long* ids,int* counts){
    int i=threadIdx.x;
    if(blockIdx.x<R){
        if(blockIdx.x==0 && i<R) counts[i]=0;
        Mail* dest=peers.p[blockIdx.x];
        if(!i) dest->active[rank]=rows;
        for(int j=i;j<rows*8;j+=blockDim.x)
            dest->route[rank*T+j/8].e[j%8]=(int)ids[j];
        return;
    }
    int r=blockIdx.x-R;
    __shared__ uint4 packets[384];
'''
    segment=s[b:s.index('        peers.p[rank]->local[r]',b)]
    segment=segment.replace('256',str(width)).replace('data[3]',f'data[{768//width}]').replace('j<3;',f'j<{768//width};')
    segment=segment.replace('        peers.p[rank]->local_scale[r]=scale;','')
    kernel+=segment+'''        reinterpret_cast<Code*>(packets)[j*blockDim.x+i]=q;
    }
    __syncthreads();
    const int lane=i%64,off=rank*T+r;
    for(int k=i/64;k<8;k+=blockDim.x/64){
        int target=(int)ids[r*8+k]>>4;
        if(target<0 || target>=R) continue;
        bool first=true;
        #pragma unroll
        for(int u=0;u<7;u++)
            if(u<k && ((int)ids[r*8+u]>>4)==target) first=false;
        if(!first) continue;
        auto* peer=peers.p[target];
        if(!lane) peer->scale[off]=scale;
        auto* dst=reinterpret_cast<uint4*>(peer->payload[off]);
        #pragma unroll
        for(int j=0;j<6;j++) dst[j*64+lane]=packets[j*64+lane];
    }
}

'''
    s=s[:a]+kernel+s[s.index('// Each block owns'):]
    s=s[:s.index('    dispatch<<<')]+f'    send<<<R+rows,{width},0,stream>>>(*peers,rank,rows,x,ids,counts);\n'+s[s.index('    notify_all<<<'):]
    Path(f"peer{n}.hip").write_text(s)
    for stem in ("peer","check_peer"):
        code=Path(stem+"21.py").read_text().replace("peer21",f"peer{n}")
        compile(code,stem,"exec")
        Path(f"{stem}{n}.py").write_text(code)
    subprocess.run(f"hipcc -std=c++17 -O3 --offload-arch=gfx938 -fPIC -shared -x hip peer{n}.hip -o libpeer{n}.so".split(),check=True)
s=Path("route22.py").read_text().replace('route22.py','route25.py')
for n in (22,23,24):
    s=s.replace(f'peer{n}',f'peer{n+3}')
# Only 256 threads passed EP16. Never replay unchecked variants.
s=s.replace(',peer26,peer27','').replace(',peer26.PeerGroup(group),peer27.PeerGroup(group)','').replace('/peer26/peer27','')
assert 'peer26' not in s and 'peer27' not in s
compile(s,'route25.py','exec')
Path('route25.py').write_text(s)
