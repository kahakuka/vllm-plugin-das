"""Stage quantized source tokens in cacheable local memory before peer sends."""
from pathlib import Path
import subprocess

s=Path('peer14.hip').read_text()
s=s.replace('    alignas(16) Code local[T][V];','};\nstruct Local {\n    alignas(16) Code local[T][V];')
s=s.replace('ids,int* counts){','ids,int* counts,Local* tmp){')
s=s.replace('const Vec* x,const long* ids){','const Vec* x,const long* ids,Local* tmp){')
s=s.replace('peers.p[rank]->local','tmp->local')
s=s.replace('ids,int* counts,hipStream_t stream','ids,int* counts,Local* tmp,hipStream_t stream')
s=s.replace('rank,x,ids);','rank,x,ids,tmp);').replace('rows,ids,counts);','rows,ids,counts,tmp);')
assert s.count('Local* tmp')==3 and s.count('tmp->local')==4
Path('peer17.hip').write_text(s)
for name in ('peer14.py','check_peer14.py','route14.py'):
    src=Path(name).read_text().replace('peer14','peer17').replace('route14','route17')
    if name=='route14.py':
        src=src.replace('peer12','peer14').replace('m in (24,36)','m in (30,33)')
    if name=='peer14.py':
        src=src.replace('lib.scatter.argtypes=[P,I,I]+[P]*4','lib.scatter.argtypes=[P,I,I]+[P]*5')
        src=src.replace('        checked(self.lib.scatter','        tmp=x.new_empty(72*6148+16,dtype=torch.int8)\n        checked(self.lib.scatter')
        src=src.replace('ids.data_ptr(),count.data_ptr(),stream','ids.data_ptr(),count.data_ptr(),tmp.data_ptr(),stream')
        assert src.count('tmp.data_ptr()')==1
    dest=Path(name.replace('14','17'))
    compile(src,str(dest),'exec')
    dest.write_text(src)
subprocess.run('hipcc -std=c++17 -O3 --offload-arch=gfx938 -fPIC -shared -x hip peer17.hip -o libpeer17.so'.split(),check=True)
