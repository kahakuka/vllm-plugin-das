"""Use the validated peer6 kernels on one auxiliary stream for each EP group."""
from pathlib import Path

s=Path('peer6.py').read_text().replace('self.group=group','self.group=group\n        self.side=torch.cuda.Stream()')
s=s.replace('stream=torch.cuda.current_stream().cuda_stream','main=torch.cuda.current_stream()\n        self.side.wait_stream(main)\n        stream=self.side.cuda_stream')
assert s.count('        def recv():')==2
for launch,args in [('received','x,ids'),('finish','y,ids,w,pos')]:
    a=s.index('        def recv():')
    b=s.index('        return ',a)
    block=s[a:b].splitlines()
    assert 'self.lib.'+launch in block[1]
    s=s[:a]+'\n'.join(line[4:] for line in block[1:])+f'''
        def recv(keep=({args})):
            main.wait_stream(self.side)
'''+s[b:]
compile(s,'peer8.py','exec')
Path('peer8.py').write_text(s)
Path('check_peer8.py').write_text(Path('check_peer7.py').read_text().replace('peer7','peer8'))

s=Path("route7.py").read_text().replace('peer7','peer8').replace('route7','route8')
s=s.replace('from lease import check','''from lease import check
from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm
from lightop.quant import per_token_quant_int8''')
s=s.replace('        for m in (24,36):','''        def weight(n,k):
            return torch.randint(-127,128,(n,k),dtype=torch.int8,device='cuda'),torch.rand(n,1,device='cuda')/128
        up,us=weight(4096,6144)
        down,ds=weight(6144,2048)
        for m in (24,36):''')
s=s.replace('                hook()\n                fill_tokens','''                q,scale=per_token_quant_int8(x)
                gate=try_scaled_mm(q,up,scale,us)
                hook()
                fill_tokens''')
s=s.replace('                hook()\n                return pair,counts,out','''                a,b=gate.chunk(2,-1)
                q,scale=per_token_quant_int8(torch.nn.functional.silu(a)*b)
                shared=try_scaled_mm(q,down,scale,ds)
                hook()
                return (pair,counts,out),shared''')
s=s.replace('                    d=compare(graphs[0][1],graphs[j][1])','''                    orig,test=graphs[0][1],graphs[j][1]
                    assert orig[1].equal(test[1])
                    d=compare(orig[0],test[0])''')
compile(s,'route8.py','exec')
Path('route8.py').write_text(s)
