"""Summarize complete requests and track improving latency and throughput."""
from pathlib import Path
import csv, json, statistics

rows=list(map(json.loads,Path('results.jsonl').read_text().splitlines()))
rows=[r for r in rows if not r['label'].startswith('diag_')]
scores={}
with open('results.csv','w',newline='') as f:
    for row in rows:
        folder=Path('runs')/row['label']
        data=json.loads((folder/('c'+row['tier'])/'bench.json').read_text())['rows']
        values=sorted(r['generation_ms']/1077 for r in data)
        row['p99_tpot_ms']=values[(len(values)*99-1)//100]
        row.setdefault('cards',16)
        row['card_during_generation']=row['concurrency']*60000/(row['cards']*row['mean_tpot_ms'])
        if not scores:
            writer=csv.DictWriter(f,fieldnames=list(row))
            writer.writeheader()
        writer.writerow(row)
        if not row['verified'] or row['failed']:
            continue
        tpm=row['tpm']
        ms=row['mean_tpot_ms']
        long_run = int(row['tier'].split('x')[1]) >= 10
        for criterion,value in [('throughput',tpm),('latency',-ms),('under25',tpm if ms<25 else 0),
                                ('long_under25',tpm if long_run and ms<25 else 0),
                                ('long_throughput',tpm if long_run else 0)]:
            if value>scores.get(criterion,-1e9) and value!=0:
                scores[criterion]=value
                dest=Path('improvements')/f"{criterion}_{row['label']}_c{row['tier']}_{ms:.2f}ms_{tpm:.0f}tpm"
                dest.mkdir(exist_ok=True,parents=True)
                (dest/'metrics.json').write_text(json.dumps(row,indent=2))
                for key,src in [('trial',folder),('measurements',folder/('c'+row['tier'])),('server.log',Path(json.loads((folder/'service.json').read_text())['log']))]:
                    if not (dest/key).is_symlink():
                        (dest/key).symlink_to(src.absolute())
print(len(rows),'tiers',sum(r['completed'] for r in rows),'requests',scores)
