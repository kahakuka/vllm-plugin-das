import json,sys
from pathlib import Path
path=Path('plan.json')
p=json.loads(path.read_text())
name,source,env,*tiers=sys.argv[1:]
assert not any(t['name']==name for t in p)
t=next(t for t in p if t['name']==source)
p.append(dict(t,name=name,env=dict(t['env'],**json.loads(env)),tiers=tiers or t['tiers']))
path.with_suffix('.new').write_text(json.dumps(p,indent=2))
path.with_suffix('.new').replace(path)
