"""Group repeated long tests without pooling good and bad latency values."""
from pathlib import Path
from collections import defaultdict
import csv
from report import read

groups=defaultdict(list)
for path in Path('runs').glob('*/*/summary.json'):
    row=read(path)
    if row[2]==10*row[1]:
        groups[row[13],row[1],'slot' in row[14]].append(row)
rows=[]
for (config,c,slot),group in groups.items():
    if len(group)<2:
        continue
    ok=all(x[12]=='长测达标' for x in group)
    rows.append([config,c,slot,len(group),sum(a[2] for a in group),min(a[6] for a in group),max(a[6] for a in group),min(a[10] for a in group),max(a[10] for a in group),ok])
rows.sort(key=lambda x:(x[-1],x[7]),reverse=True)
with open('repeats.csv','w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f)
    w.writerow(['配置','并发','固定每卡并发','轮数','请求数','最低客户端均值 ms','最高客户端均值 ms','最低单卡 TPM','最高单卡 TPM','每轮均通过延迟门槛'])
    w.writerows(rows)
for r in rows:
    print(r[0],r[1],r[-1],round(r[6],5),round(r[7],2))
