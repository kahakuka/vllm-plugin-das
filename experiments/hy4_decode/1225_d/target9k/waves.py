import json,sys,statistics as st
from pathlib import Path
for path in sys.argv[1:]:
    d=json.loads(Path(path).read_text())
    c=d['concurrency']
    rows=sorted(d['rows'],key=lambda r:r['index'])
    print(path)
    for i in range(0,len(rows),c):
        wave=rows[i:i+c]
        times=[r['generation_ms']/1077 for r in wave]
        print(i//c+1,'TTFT',round(st.mean(r['ttft_ms'] for r in wave)), 'TPOT',*[round(f(times),3) for f in (min,st.mean,max)],'chunks', round(st.mean(r['stream_chunks'] for r in wave),1))
