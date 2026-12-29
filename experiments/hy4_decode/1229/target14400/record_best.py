"""Publish a verified ten-wave improvement without changing the 14400 TPM stop gate."""
from pathlib import Path
import hashlib
import shutil
import json
import subprocess
import sys
import tempfile

from report import read

dest = Path(sys.argv[1])
row = read(dest/'summary.json')
subprocess.run(['python3','verify_k5.py',str(dest)],check=True)
r = json.loads((dest/'summary.json').read_text())
assert r['waves']==10 and r['latency_ok'] and not r['label'].startswith('diag_')
assert r['label'].endswith('_confirm') and r['accept_length']>0
active=json.loads((dest.parent/'active_config.json').read_text())
spec=active['--speculative-config']
assert spec['method']=='dfly' and spec['num_speculative_tokens']==5
assert spec['rejection_sample_method']=='synthetic' and spec['synthetic_acceptance_length']==4
assert active['--kv-transfer-config']==dict(kv_connector='DecodeBenchConnector',kv_role='kv_both',kv_connector_extra_config=dict(startup_fill=True))
prev = max(json.loads(p.read_text())['tpm'] for p in Path('..').glob('best_*/confirmed.json'))
if row[10] <= prev:
    print('unchanged',prev)
    sys.exit()
out=Path('..')/f'best_{int(row[10])}'
assert not out.exists()
subprocess.run(['python3','finalize15.py',str(dest/'summary.json')],check=True)
with tempfile.TemporaryDirectory(dir='..') as tmp:
    root = Path(tmp)/out.name
    root.mkdir()
    archive = Path('validated.tar.gz')
    shutil.copyfile(archive,root/archive)
    subprocess.run(['tar','-xzf',str(archive),'-C',str(root)],check=True)
    (root/'payloads').symlink_to(Path('payloads').resolve())
    env=json.loads((root/'runs'/r['label'].removesuffix('_confirm')/'env.json').read_text())
    subprocess.run(['bash','restore.sh',env['D_OVERLAY']],cwd=root,check=True)
    assert read(root/dest/'summary.json')==row
    (root/'README.md').write_text(
        f"# HY4-Channel D 端 {row[10]:.4f} TPM\n\n"
        f"16 卡，TP2 DP8 EP16，DFly K5 合成命中 4，DecodeBenchConnector kv_both startup_fill。"
        f"122112/1078，{row[1]} 并发，{row[3]}/{row[2]} 成功。客户端 mean TPOT {row[6]:.8f} ms，"
        f"P95 {row[7]:.8f} ms，{row[9]:.8f} RPS。双指标达标情况见 confirmed.csv。\n"
        f"\n逐请求结果位于 {dest}/bench.json。复现脚本为 serve_{r['label'].removesuffix('_confirm')}.sh。\n")
    manifest=[f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(root)}\n'
              for p in sorted(root.rglob('*')) if p.is_file() and not p.is_symlink()]
    (root/'SHA256SUMS').write_text(''.join(manifest))
    subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=root,check=True)
    root.rename(out)
print(out)
