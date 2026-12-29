import csv, json
from pathlib import Path
from statistics import mean
from math import isclose
from metrics import deltas

def read(path):
    summary=json.loads(path.read_text())
    raw=json.loads((path.parent/'bench.json').read_text())
    rows=raw.pop('rows')
    c=raw['concurrency']
    count=c*summary['waves']
    assert len(rows)==raw['completed']==count
    assert not raw['failed'] and all(x['completion_tokens']==1078 and x['prompt_tokens']==122112 for x in rows)
    assert len(set(x['index'] for x in rows))==count
    times=sorted(x['generation_ms']/1077 for x in rows)
    avg=mean(times)
    rps=count/raw['duration_s']
    tps=rps*1078
    tpm=tps*60/summary['cards']
    assert isclose(avg,summary['mean_tpot_ms']) and isclose(tpm,summary['tpm'])
    assert isclose(times[(95*count-1)//100],summary['p95_tpot_ms'])
    if (path.parent/'bench_after.prom').exists():
        assert deltas(path.parent)=={key:summary[key] for key in deltas(path.parent)}
    valid=summary['verified'] and summary['server_requests']==count
    ok=summary['waves']>1 and valid and avg<25
    assert ok==summary['latency_ok']
    label='预热' if summary['waves']==1 else '校验失败' if not valid else '超时限' if avg>=25 else '长测延迟合格' if summary['waves']>=10 else '短测延迟合格'
    return ['122112/1078',c,count,count,f"DFly K{summary['k_effective']:g} 命中4",('TP2 DP8 EP16' if summary.get('dp',16)==8 else 'DP16 EP16'),avg,summary['p95_tpot_ms'],tps,rps,tpm,summary['server_tpot_ms'],label,summary['label'],summary['tier'],summary['accept_length'],summary['preemptions'],summary['pass']]

if __name__=='__main__':
    rows=sorted((read(p) for p in Path('runs').glob('*/*/summary.json')), key=lambda x:-x[10])
    head=['输入/输出','max并发数','num_prompts','请求成功','mtp/dspark','并行策略','客户端 mean TPOT (ms)','P95 TPOT (ms)','输出吞吐 (tok/s)','rps','单卡输出 TPM','服务端 mean TPOT (ms)','客户端延迟判定','配置','档位','实际平均接受长度','抢占数','同时满足TPM目标']
    for name,selected in [('all',rows),('long_pass',[a for a in rows if a[12]=='长测延迟合格'])]:
        with open(name+'.csv','w',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f)
            w.writerow(head)
            w.writerows(selected)
        print(name,len(selected),[(a[13],a[14],round(a[6],5),round(a[10],2)) for a in selected[:3]])
