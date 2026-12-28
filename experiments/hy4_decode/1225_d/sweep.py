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
async def run(label, tiers):
    root = Path('runs') / label
    root.mkdir(exist_ok=True)
    for _ in range(240):
        check()
        try:
            with urllib.request.urlopen(url+'/health', timeout=2) as resp:
                if resp.status == 200 and Path('payloads/ready').exists():
                    break
        except OSError:
            pass
        await asyncio.sleep(3)
    else:
        raise TimeoutError('service or inputs not ready')
    (root/'service.json').write_bytes(Path('run_d.json').read_bytes())
    cards=json.loads((root/'service.json').read_text()).get('cards',16)
    bench_token_ids.DP_RANKS=cards
    extra=Path('payloads/extra.json')
    available=200+(len(json.loads(extra.read_text())['extra']) if extra.exists() else 0)
    bodies = [Path(f'payloads/{i}').read_bytes() for i in range(available)]
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=512,force_close=True),timeout=aiohttp.ClientTimeout(total=1200)) as client:
        for spec in tiers:
            check()
            c, waves = map(int, spec.split('x'))
            dest = root / ('c'+spec)
            dest.mkdir()
            args = SimpleNamespace(endpoint=url, out=dest, pin_dp=True,offset=0)
            (dest/'inputs.json').write_text(json.dumps(dict(available=available,unique=min(available,c*waves))))
            await phase(client, args, (bodies*((c*waves+available-1)//available))[:c*waves], c, 1078, 'bench')
            r=json.loads((dest/'bench.json').read_text())
            r.pop('rows')
            r.update(label=label,tier=spec,tpm=r['rps']*1078*60/cards,cards=cards)
            from metrics import deltas
            r.update(deltas(dest))
            r['pass']=not label.startswith('diag_') and r['mean_tpot_ms']<25 and r['tpm']>18000 and not r['failed'] and r['verified']
            (dest/'summary.json').write_text(json.dumps(r,indent=2))
            with open('results.jsonl','a') as f:
                print(json.dumps(r),file=f)
            print('RESULT', spec, r['mean_tpot_ms'],r['tpm'])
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
asyncio.run(run(sys.argv[1],sys.argv[2:]))
