"""Run the normal vLLM entry point on idle hardware without the capabilities export."""
from pathlib import Path
import json,os,subprocess
from lease import check
from wait_free import wait_free

check()
wait_free()
env={**os.environ,**json.load(open('runs/low4_q2/env.json'))}
env.pop('HCU_ADAPTER_VLLM_REQUIRED_CAPABILITIES',None)
assert not env.get('HCU_ADAPTER_VLLM_REQUIRED_EXTENSIONS')
s=Path('serve_d_126.sh').read_text()
s='\n'.join(line for line in s.splitlines() if not line.startswith('export HCU_ADAPTER_VLLM_REQUIRED_CAPABILITIES='))
assert 'HCU_ADAPTER_VLLM_REQUIRED_CAPABILITIES' not in s
log=Path('logs/serve_without_caps.log')
with log.open('xb') as out:
    result=subprocess.run(['timeout','-k','15s','120s','bash','-c',s,'./serve_d_126.sh'],env=env,stdout=out,stderr=subprocess.STDOUT)
print('serve exit',result.returncode)
msg=log.read_text()
assert result.returncode==1 and 'validation error for SpeculativeConfig' in msg and "input_value='dfly'" in msg
print('Confirmed: native serve rejects dfly without explicit capabilities')
