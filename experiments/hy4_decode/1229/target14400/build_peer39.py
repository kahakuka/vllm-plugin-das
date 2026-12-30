"""Produce a separate shared-expert INT8 code path inside EP quantization."""
from pathlib import Path
import subprocess
s=Path('peer36.hip').read_text().replace('const long* slots,int* counts','const long* slots,int* counts,Code* local,float* scales')
s=s.replace('ids,slots,counts);','ids,slots,counts,local,scales);')
s=s.replace('    __shared__ float factor;','    __shared__ float factor,local_factor;')
s=s.replace('        peak=fmaxf(peak,1.e-6f);','''        local_factor=peak==0 ? 0.f : 127.f/peak;
        scales[r]=peak/127.f;
        peak=fmaxf(peak,1.e-6f);''')
s=s.replace('        reinterpret_cast<Code*>(packets)[j*blockDim.x+i]=q;','''        reinterpret_cast<Code*>(packets)[j*blockDim.x+i]=q;
        if(factor!=local_factor){
            #pragma unroll
            for(int u=0;u<8;u++) q.x[u]=(signed char)nearbyintf(float(data[j].x[u])*local_factor);
        }
        local[r*V+j*blockDim.x+i]=q;''')
assert s.count('local_factor')==4
Path('peer39.hip').write_text(s)
subprocess.run('hipcc -std=c++17 -O3 --offload-arch=gfx938 -fPIC -shared -x hip peer39.hip -o libpeer39.so'.split(),check=True)
s=Path('peer36.py').read_text().replace('libpeer36.so','libpeer39.so').replace('lib.scatter.argtypes=[P,I,I]+[P]*5','lib.scatter.argtypes=[P,I,I]+[P]*7')
s=s.replace('        checked(self.lib.scatter(','        codes=torch.empty_like(x,dtype=torch.int8)\n        scales=x.new_empty((m,1),dtype=torch.float32)\n        checked(self.lib.scatter(')
s=s.replace('slots.data_ptr(),count.data_ptr(),stream','slots.data_ptr(),count.data_ptr(),codes.data_ptr(),scales.data_ptr(),stream')
s=s.replace('        return (data,scale),count,pos,recv','        recv.local_quant=(codes,scales)\n        return (data,scale),count,pos,recv')
Path('peer39.py').write_text(s)
s=Path('check_peer36.py').read_text().replace('peer36','peer39')
s=s.replace('            def candidate():','''            def compare_local(quant):
                from lightop import op
                q,s=quant
                rq,rs=torch.empty_like(q),torch.empty_like(s)
                smooth=torch.ones(6144,dtype=torch.float32,device=x.device)
                op.per_token_dynamic_quant_int8(rq,x,rs,smooth,False,-1.0)
                assert torch.equal(rq,q) and torch.equal(rs,s), (rank,(q!=rq).sum(),(s!=rs).sum())
            local=[]
            def candidate():''')
s=s.replace('peer.dispatch(x,ids,cap,slots)','peer.dispatch(x,ids,cap,slots)\n                local.append(hook.local_quant)')
s=s.replace('            diff=compare(ref,cand)','            compare_local(local[-1])\n            diff=compare(ref,cand)')
s=s.replace('                d=compare(graphs','                compare_local(local[-1])\n                d=compare(graphs')
Path('check_peer39.py').write_text(s)
s=Path('route_split_send.py').read_text().replace('peer36,peer37,peer38','peer36,peer39').replace('peer37.PeerGroup(group),peer38.PeerGroup(group)','peer39.PeerGroup(group)').replace('peer36/37/38','peer36/39').replace('route_split_send.py','route39.py').replace('range(21)','range(20)')
s=s.replace('            def shared_gate():\n                q,scale=per_token_quant_int8(x)','''            from lightop import op
            smooth=torch.ones(6144,dtype=torch.float32,device=x.device)
            def shared_gate(hook):
                if hasattr(hook,'local_quant'):
                    q,scale=hook.local_quant
                else:
                    q=torch.empty_like(x,dtype=torch.int8)
                    scale=x.new_empty((m,1),dtype=torch.float32)
                    op.per_token_dynamic_quant_int8(q,x,scale,smooth,False,-1.0)''').replace('gate=shared_gate()','gate=shared_gate(hook)')
Path('route39.py').write_text(s)
