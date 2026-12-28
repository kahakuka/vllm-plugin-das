from pathlib import Path
a=Path('block_mla.py').read_text().replace('N:tl.constexpr, D:', 'H:tl.constexpr, N:tl.constexpr, D:')
a=a.replace('p=tl.program_id(0)','p=tl.program_id(0)//(64//H)').replace('h=tl.arange(0,64)','h=tl.program_id(0)%(64//H)*H+tl.arange(0,H)')
a=a.replace('warps,reuse):','warps,reuse,h,mw):').replace('rows*parts,)]','rows*parts*(64//h),)]').replace('kv.shape[0],n,d','kv.shape[0],h,n,d').replace('num_warps=2','num_warps=mw')
Path('head_mla.py').write_text(a)
