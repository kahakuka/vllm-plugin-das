"""Recalculate K5 client timing and throughput, then validate token counts and serving flags."""
import json
from pathlib import Path
import subprocess
import sys
from report import read

for arg in sys.argv[1:]:
    path = Path(arg)
    summary = json.loads((path / 'summary.json').read_text())
    row = read(path / 'summary.json')
    base = path.parent.with_name(summary['label'].removesuffix('_confirm'))
    assert (base/'service.json').read_bytes()==(path.parent/'service.json').read_bytes()
    env = json.loads((base/'env.json').read_text())
    assert env['D_K']=='5' and env['D_DP']=='8' and env['D_TP']=='2'
    script = (base/'serve_d_126.sh').read_text()
    for setting in ('"method":"dfly"', '"rejection_sample_method":"synthetic"',
                    '"synthetic_acceptance_length":4.0', 'DecodeBenchConnector',
                    '"kv_role":"kv_both"', '"startup_fill":true'):
        assert setting in script
    assert summary['cards']==16 and summary['dp']==8 and summary['k_effective']==5
    assert summary['verified'] and summary['server_requests']==row[3]
    assert summary['preemptions']==0 and abs(summary['accept_length']-4)<.05
    assert summary['pass']==(not summary['label'].startswith('diag_') and
        summary['waves']==10 and row[6]<25 and row[10]>=14000)
    if 'stage_12000' in summary:
        assert summary['stage_12000']==(not summary['label'].startswith('diag_') and
            summary['waves']==10 and row[6]<25 and row[10]>=12000)
    print(json.dumps(summary, indent=2),flush=True)
    for tool in ['check_pages44.py','waves.py','latency44.py']:
        subprocess.run([sys.executable,tool,arg],check=True)
