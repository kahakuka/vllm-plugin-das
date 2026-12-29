"""Exercise production sweep gates and confirmation side effects without GPU work."""
from pathlib import Path
import ast
import json
import os
from tempfile import TemporaryDirectory
from unittest.mock import patch
import tune
tree=ast.parse(Path('sweep.py').read_text())
gate=[n for n in ast.walk(tree) if isinstance(n,ast.Assign) and ast.unparse(n.targets[0]) in
      ("r['latency_ok']","r['stage_12000']","r['pass']")]
assert len(gate)==3
code=compile(ast.Module(gate,type_ignores=[]),'sweep.py','exec')
def result(tpm,mean,waves=10,cards=16,verified=True,label='sample_confirm'):
    c,dp=64,8
    r=dict(tpm=tpm,mean_tpot_ms=mean,verified=verified,k_effective=5,failed=0,
           server_requests=c*waves,completed=c*waves,cards=cards,dp=dp,waves=waves,
           label=label,concurrency=c,fixed_slots=False)
    exec(code,locals())
    return r
for tpot in (24.999999999,25.,25.00001):
    for tpm in (11999.99,12000.,13999.99,14000.):
        r=result(tpm,tpot)
        assert r['stage_12000']==(tpm>=12000 and tpot<25)
        assert r['pass']==(tpm>=14000 and tpot<25)
for option in (dict(waves=3),dict(cards=8),dict(verified=False),dict(label='diag_bad')):
    assert not result(14500,24,**option)['stage_12000']
cwd=Path.cwd()
with TemporaryDirectory() as tmp, patch('tune.measure'), patch('tune.say'), patch('report.read'), patch('tune.subprocess.run') as run:
    os.chdir(tmp)
    try:
        p=Path('runs/sample_confirm/c64x10/summary.json')
        p.parent.mkdir(parents=True)
        for tpm in (12000,14000):
            p.write_text(json.dumps(result(tpm,24.99)))
            with patch('tune.results',return_value=[result(tpm,24.99,3,label='sample')]):
                tune.confirm('sample')
            assert json.loads(Path('stage_12000.json').read_text())['tpm']==12000
            assert Path('STOP').exists()==Path('confirmed.json').exists()==(tpm==14000)
        assert run.call_count==2
    finally:
        os.chdir(cwd)
print('stage and strict latency checks passed')
