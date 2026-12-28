from pathlib import Path
for file in ['mla1','ch1']:
    rows=Path('logs/'+file+'.log').read_text().splitlines()
    if not rows:continue
    if file=='mla1':
        for k,i in [('partial',6),('merge',3)]:
            a=[row.split() for row in rows if row.startswith(k+' ')]
            for n in ['64','128','32']:
                b=sorted([r for r in a if r[1]==n],key=lambda r:float(r[i]))
                if b: print(len(b),' '.join(b[0]))
    else:
        s={}
        for r in map(str.split,rows):
            if len(r)==3 and r[1] in {'reduce_scatter','index_gather','all_gather','all_reduce'}:
                s.setdefault(r[0],[]).append(float(r[2]))
        for k,v in s.items(): print(k,v,round(sum(v[:2]),2))
    print(file,rows[-1][:100])
