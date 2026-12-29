"""Profile the current attention and split the communication spans using device ticks."""
from pathlib import Path
s=Path('build_diag66.py').read_text().replace('diag66','trace72').replace('join66','focus72').replace('detail66','trace72')
exec(compile(s,'build_diag66.py','exec'))
edit(pkg+'peer6.py',
     ('        checked(self.lib.scatter(','''        from .stamp import sub
        sub(10)
        checked(self.lib.scatter('''),
     ('        def recv():\n            checked(self.lib.received(','''        sub(11)
        def recv():
            sub(12)
            checked(self.lib.received('''),
     ('        checked(self.lib.gather_ep(','''        from .stamp import sub
        sub(13)
        checked(self.lib.gather_ep('''),
     ('        def recv():\n            checked(self.lib.finish(','''        sub(14)
        def recv():
            sub(15)
            checked(self.lib.finish('''))
s=Path('read_detail66.py').read_text().replace('detail66','trace72').replace('(80,88)','(80,88,96)')
s=s.replace('*np.moveaxis(a[...,8:13],-1,0)', '''a[...,8],*np.moveaxis(b[...,10:13],-1,0),
                    *np.moveaxis(a[...,9:13],-1,0),*np.moveaxis(b[...,13:16],-1,0)''')
s=s.replace('post dispatch up act down combine finish','post route send shared_up recv up act down prepare_return send_back shared_down reduce finish')
assert 'shared_down' in s and 'b[...,13:16]' in s
compile(s,'read_trace72.py','exec')
Path('read_trace72.py').write_text(s)
