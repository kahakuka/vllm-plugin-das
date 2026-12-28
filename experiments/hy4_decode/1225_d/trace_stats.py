"""List GPU time spent in each kernel and gaps in one rank's trace."""
import collections, gzip, json, sys
from pathlib import Path
for filename in sys.argv[1:]:
    path=Path(filename)
    with (gzip.open if path.suffix=='.gz' else open)(path,'rt') as f:
        events=json.load(f)['traceEvents']
    kernels=sorted((e for e in events if e.get('cat') in ('kernel','gpu_memcpy','gpu_memset') and 'dur' in e),key=lambda e:e['ts'])
    if not kernels:
        print(path.name,collections.Counter(e.get('cat') for e in events).most_common(10))
        continue
    totals=collections.Counter()
    counts=collections.Counter()
    end=start=kernels[0]['ts']
    busy=0
    for e in kernels:
        name=e['name'].split('<')[0].replace('void ','').split('(')[0]
        totals[name]+=e['dur']
        counts[name]+=1
        stop=e['ts']+e['dur']
        busy+=max(0,stop-max(end,e['ts']))
        end=max(end,stop)
    print(path.name,len(kernels),'elapsed(ms)',round((end-start)/1000,2),'busy(ms)',round(busy/1000,2))
    for name,total in totals.most_common(30):
        print(f'{total/1000:7.2f} ms {counts[name]:5d} calls {total/counts[name]:7.2f} us',name[:92])
