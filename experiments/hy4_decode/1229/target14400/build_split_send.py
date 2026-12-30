"""Probe two or four independent CTAs per row, with one writer per unique destination."""
from pathlib import Path
import subprocess
for version,blocks in ((37,2),(38,4)):
    s=Path('peer36.hip').read_text()
    assert s.count('int r=blockIdx.x-R;')==1
    s=s.replace('int r=blockIdx.x-R;',f'''int r=(blockIdx.x-R)%rows;
    int slice=(blockIdx.x-R)/rows;
    constexpr int routes={8//blocks};''')
    s=s.replace('for(int k=i/64;k<8;k+=blockDim.x/64){','''for(int jroute=i/64;jroute<routes;jroute+=blockDim.x/64){
        int k=slice*routes+jroute;''')
    s=s.replace('send<<<R+rows,256',f'send<<<R+rows*{blocks},256')
    assert 'int k=slice*routes' in s
    Path(f'peer{version}.hip').write_text(s)
    subprocess.run(f'hipcc -std=c++17 -O3 --offload-arch=gfx938 -fPIC -shared -x hip peer{version}.hip -o libpeer{version}.so'.split(),check=True)
    for name in ('peer','check_peer'):
        s=Path(name+'36.py').read_text().replace('peer36','peer'+str(version))
        Path(f'{name}{version}.py').write_text(s)
s=Path('route36.py').read_text().replace('import peer35,peer36','import peer36,peer37,peer38')
s=s.replace('peer35.PeerGroup(group),peer36.PeerGroup(group)','peer36.PeerGroup(group),peer37.PeerGroup(group),peer38.PeerGroup(group)')
a=s.index('                if peer is peers[1]:')
b=s.index('                gate=shared_gate()',a)
s=s[:a]+'''                pair,counts,pos,hook=peer.dispatch(x,ids,cap,slots)
'''+s[b:]
a=s.index('                if peer:')
b=s.index('                shared=shared_down(gate)',a)
s=s[:a]+'''                out=torch.empty_like(x)
                hook=peer.combine(temp,ids,w,pos,out)
'''+s[b:]
s=s.replace('route36.py','route_split_send.py').replace('peer35/36','peer36/37/38').replace('range(20)','range(21)')
Path('route_split_send.py').write_text(s)
