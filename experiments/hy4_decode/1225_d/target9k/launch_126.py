import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime

base = Path(__file__).resolve().parent
from lease import check, MARK
check()
os.environ[MARK] = str(base)
role = sys.argv[1]
script = {'p': 'serve_p.sh', 'd': 'serve_d_126.sh', 'd_replay': 'serve_d_replay_126.sh', 'd_replay_ht': 'serve_d_replay_ht_126.sh', 'gen': 'prepare_data.sh', 'bench': 'run_pdbench.sh', 'fixed': 'run_fixed_tokens.sh', 'ids': 'run_token_ids.sh'}[role]
stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
log = base / 'logs' / f'{role}_{stamp}.log'
with log.open('xb') as output:
    proc = subprocess.Popen(['bash', str(base / script), *sys.argv[2:]], cwd=base,
                            stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                            start_new_session=True)
record = {'role': role, 'dp': int(os.environ.get('D_DP','16')), 'cards': int(os.environ.get('D_DP','16')) * int(os.environ.get('D_TP','1')), 'pid': proc.pid, 'pgid': proc.pid, 'log': str(log),
          'start_ticks': Path(f'/proc/{proc.pid}/stat').read_text().rsplit(') ', 1)[1].split()[19],
          'pid_namespace': os.readlink('/proc/self/ns/pid'), 'args': sys.argv[2:]}
tmp = base / f'run_{role}.tmp'
tmp.write_text(json.dumps(record, indent=2))
tmp.replace(base / f'run_{role}.json')
print(json.dumps(record))
