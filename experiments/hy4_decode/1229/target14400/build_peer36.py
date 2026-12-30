"""Map logical expert IDs during dispatch, keeping negative skip slots unchanged."""
from pathlib import Path
import subprocess
s=Path('peer35.hip').read_text()
s=s.replace('const long* ids,int* counts','const long* ids,const long* slots,int* counts')
s=s.replace('dest->route[rank*T+j/8].e[j%8]=(int)ids[j];','dest->route[rank*T+j/8].e[j%8]=ids[j]<0 ? -1 : (int)slots[ids[j]];')
s=s.replace('    __shared__ uint4 packets[384];','''    __shared__ int target_rank[8];
    if(i<8){
        long e=ids[r*8+i];
        target_rank[i]=e<0 ? -1 : (int)slots[e]>>4;
    }
    __shared__ uint4 packets[384];''')
s=s.replace('(int)ids[r*8+k]>>4','target_rank[k]').replace('((int)ids[r*8+u]>>4)','target_rank[u]')
s=s.replace('rank,rows,x,ids,counts);','rank,rows,x,ids,slots,counts);')
assert s.count('target_rank[')==4 and s.count('const long* slots')==2
Path('peer36.hip').write_text(s)
subprocess.run('hipcc -std=c++17 -O3 --offload-arch=gfx938 -fPIC -shared -x hip peer36.hip -o libpeer36.so'.split(),check=True)
def transport(s):
    s=s.replace('libpeer35.so','libpeer36.so').replace('lib.scatter.argtypes=[P,I,I]+[P]*4','lib.scatter.argtypes=[P,I,I]+[P]*5')
    s=s.replace('def dispatch(self,x,ids,cap):','''def dispatch(self,x,ids,cap,slots):
        assert slots.dtype==torch.long and slots.shape==(257,) and slots.device==x.device and slots.is_contiguous()''')
    s=s.replace('x.data_ptr(),ids.data_ptr(),count.data_ptr()', 'x.data_ptr(),ids.data_ptr(),slots.data_ptr(),count.data_ptr()')
    assert 'slots.data_ptr()' in s and 'lib.scatter.argtypes=[P,I,I]+[P]*5' in s
    return s
if __name__=='__main__':
    Path('peer36.py').write_text(transport(Path('peer35.py').read_text()))
    s=Path('check_peer35.py').read_text().replace('peer35','peer36')
    s=s.replace('            def native():','''            slots=torch.cat((torch.randperm(256),torch.tensor([-1]))).cuda()
            def native():''')
    s=s.replace('                    x,ids,w,cap,','                    x,slots[ids],w,cap,').replace('combine(temp,ids,w,handle','combine(temp,slots[ids],w,handle').replace('peer.dispatch(x,ids,cap)','peer.dispatch(x,ids,cap,slots)')
    assert s.count('slots[ids]')==2
    Path('check_peer36.py').write_text(s)
    s=Path('route35.py').read_text().replace('peer35','peer36').replace('peer32','peer35').replace('route35','route36').replace('peer35/35','peer35/36')
    s=s.replace('            def call(peer):','''            slots=torch.cat((torch.randperm(256),torch.tensor([-1]))).cuda()
            def call(peer):''')
    s=s.replace('                if peer:\n                    pair,counts,pos,hook=peer.dispatch(x,ids,cap)','''                if peer is peers[1]:
                    pair,counts,pos,hook=peer.dispatch(x,ids,cap,slots)
                elif peer:
                    mapped=slots[ids]
                    pair,counts,pos,hook=peer.dispatch(x,mapped,cap)''')
    s=s.replace('peer.combine(temp,ids,w,pos,out)','peer.combine(temp,ids if peer is peers[1] else mapped,w,pos,out)')
    s=s.replace('''                if peer is peers[1]:
                    hook.add_shared(shared)
                else:
                    hook()
                    out=shared+out''','''                hook.add_shared(shared)''')
    assert 'mapped=slots[ids]' in s and 'peer35/36' in s
    Path('route36.py').write_text(s)
