import asyncio
import json
import sys
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace
import aiohttp
import bench_token_ids
from bench_token_ids import phase
from lease import check

url = "http://127.0.0.1:29330"
async def run(label, tiers, *, manual=False):
    root = Path('runs') / label
    root.mkdir(exist_ok=not manual, parents=True)
    check_lease = (lambda: None) if manual else check
    for _ in range(240):
        check_lease()
        try:
            with urllib.request.urlopen(url+'/health', timeout=2) as resp:
                if resp.status == 200 and Path('payloads/ready').exists():
                    break
        except OSError:
            pass
        await asyncio.sleep(3)
    else:
        raise TimeoutError('service or inputs not ready')
    if manual:
        (root/'service.json').write_text(json.dumps(dict(dp=8,cards=16,manual=True)))
    else:
        (root/'service.json').write_bytes(Path('run_d.json').read_bytes())
        pid = json.loads((root/'service.json').read_text())['pid']
        argv = Path(f'/proc/{pid}/cmdline').read_bytes().decode().split('\0')
        flags = {flag: json.loads(argv[argv.index(flag)+1])
                 for flag in ('--speculative-config', '--kv-transfer-config')}
        (root/'active_config.json').write_text(json.dumps(flags,indent=2)+'\n')
        spec = flags['--speculative-config']
        assert (spec['method'], spec['num_speculative_tokens'], spec['rejection_sample_method'],
                spec['synthetic_acceptance_length']) == ('dfly', 5, 'synthetic', 4.)
        kv = flags['--kv-transfer-config']
        assert kv['kv_connector']=='DecodeBenchConnector' and kv['kv_role']=='kv_both'
        assert kv['kv_connector_extra_config']['startup_fill'] is True
    cards=json.loads((root/'service.json').read_text()).get('cards',16)
    dp=json.loads((root/'service.json').read_text()).get('dp',cards)
    bench_token_ids.DP_RANKS=dp
    extra=Path('payloads/extra.json')
    available=200+(len(json.loads(extra.read_text())['extra']) if extra.exists() else 0)
    bodies = [Path(f'payloads/{i}').read_bytes() for i in range(available)]
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=512,force_close=True),timeout=aiohttp.ClientTimeout(total=1200)) as client:
        extra_tiers = root/'extra_tiers.json'
        if extra_tiers.exists():
            tiers[1:1] = [t for t in json.loads(extra_tiers.read_text()) if t not in tiers]
        latency_search=False
        if not manual and not label.endswith('_confirm') and not label.startswith('diag_'):
            for trial in json.loads(Path('plan.json').read_text()):
                if trial['name']==label and trial.get('latency_search'):
                    from latency_plan import should_run
                    tiers = trial['tiers']
                    latency_search=True
                    print('latency search',tiers,flush=True)
                    break
        tried = []
        for spec in tiers:
            check_lease()
            if spec == 'repeat':
                last=tried[-1]
                if last['latency_ok']:
                    spec='rep_'+last['tier']
                else:
                    spec='slot'+str(last['concurrency']-2)+'x10'
                    tiers.append('rep_'+spec)
            if spec == 'auto':
                valid = [a for a in tried if a['latency_ok'] and a['waves']==3]
                if valid:
                    best = max(valid, key=lambda a: a['tpm'])
                    choice = best['concurrency']
                    slots = best['fixed_slots']
                else:
                    choice = max(16, min(a['concurrency'] for a in tried if a['waves']==3)-4)
                    slots = True
                if any(a['waves']==10 and a['concurrency']==choice and a['fixed_slots']==slots for a in tried):
                    slots = not slots
                spec = ('slot' if slots else '') + str(choice)+'x10'
            key = spec.split('_')[-1]
            slots = key.startswith('slot')
            c, waves = map(int, key.removeprefix('slot').split('x'))
            if latency_search and waves==3 and not should_run(c,tried):
                continue
            dest = root / ('c'+spec)
            dest.mkdir()
            args = SimpleNamespace(endpoint=url, out=dest, pin_dp=True,offset=0,fixed_slots=slots)
            (dest/'inputs.json').write_text(json.dumps(dict(available=available,unique=min(available,c*waves))))
            await phase(client, args, (bodies*((c*waves+available-1)//available))[:c*waves], c, 1078, 'bench')
            r=json.loads((dest/'bench.json').read_text())
            tpot=sorted(row['generation_ms']/1077 for row in r.pop('rows'))
            r.update(p95_tpot_ms=tpot[(95*len(tpot)-1)//100],output_tps=r['rps']*1078,waves=waves,dp=dp,fixed_slots=slots)
            r.update(label=label,tier=spec,tpm=r['rps']*1078*60/cards,cards=cards)
            from metrics import deltas
            r.update(deltas(dest))
            r['latency_ok']=(waves>1 and r['mean_tpot_ms']<25 and not r['failed'] and r['verified']
                             and r['server_requests']==r['completed']==c*waves)
            r['stage_12000']=(not label.startswith('diag_') and r['latency_ok'] and r['tpm']>=12000 and waves==10
                          and cards==16 and dp==8 and r['k_effective']==5)
            r['pass']=r['stage_12000'] and r['tpm']>=14000
            tried.append(r)
            (dest/'summary.json').write_text(json.dumps(r,indent=2))
            with open('results.jsonl','a') as f:
                print(json.dumps(r),file=f)
            print('RESULT', spec, r['mean_tpot_ms'],r['tpm'])
            target=14000 if Path('stage_12000.json').exists() else 12000
            if (waves==3 and r['latency_ok'] and r['tpm']>=target and r['k_effective']==5
                    and not manual and not label.startswith('diag_')):
                break
            followup = root/'followup.json'
            if followup.exists():
                for entry in json.loads(followup.read_text()):
                    if entry not in tiers and not (root/('c'+entry)).exists():
                        tiers.append(entry)
        env_file=root/'env.json'
        if env_file.exists() and json.loads(env_file.read_text()).get('D_PROFILE_DIR'):
            dest=root/'profile_only'
            dest.mkdir()
            args=SimpleNamespace(endpoint=url,out=dest,pin_dp=True,offset=0)
            async with client.post(url+'/start_profile',json={'delay_iterations':110,'max_iterations':3}) as resp:
                resp.raise_for_status()
            try:
                await phase(client,args,bodies[:128],128,1078,'profile')
            finally:
                async with client.post(url+'/stop_profile') as resp:
                    print('stop_profile',resp.status)
if __name__=='__main__':
    if sys.argv[1]=='--manual':
        # Client only, for a separately launched TP2 DP8 service.
        asyncio.run(run('manual_'+str(int(time.time())),sys.argv[2:],manual=True))
    else:
        label = sys.argv[1]
        asyncio.run(run(label,sys.argv[2:]))
        if not label.endswith('_confirm') and not label.startswith('diag_'):
            from tune import confirm
            confirm(label)
