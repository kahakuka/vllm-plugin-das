"""Recheck the ten-wave result and export the exact winning configuration."""
import csv
import sys
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import tarfile

from report import read

def load(path):
    return Path(path).read_text()

record = Path(sys.argv[1] if sys.argv[1:] else 'confirmed.json')
r = json.loads(load(record))
name = r['label'].removesuffix('_confirm')
base = Path('runs') / name
long = Path('runs') / r['label']
dest = long / ('c'+r['tier'])
path = dest/'summary.json'
assert r == json.loads(load(path))
assert load(base/'service.json') == load(long/'service.json')
assert (dest/'bench_after.prom').exists() and (dest/'bench_before.prom').exists()
assert load(base/'active_config.json') == load(long/'active_config.json')
service_log = Path('logs') / Path(json.loads(load(base/'service.json'))['log']).name
payload_hashes = json.loads(load('payloads/ready')) + json.loads(load('payloads/extra.json'))['extra']
inputs = json.loads(load(dest/'inputs.json'))
assert len(set(payload_hashes)) == len(payload_hashes) == inputs['available']
for i, digest in enumerate(payload_hashes):
    assert hashlib.sha256(Path('payloads', str(i)).read_bytes()).hexdigest() == digest
Path('payloads.sha256').write_text(''.join(f'{digest}  payloads/{i}\n' for i, digest in enumerate(payload_hashes)))
row = read(path)
assert r['pass']==(row[10]>=14000) and r['waves']==10 and r['cards']==16 and r['dp']==8
assert (r['pass'] or sys.argv[1:]) and row[6]<25 and r['latency_ok'] and r['verified'] and not name.startswith('diag_') and r['k_effective']==5 and r['preemptions']==0
assert abs(r['accept_length']-4)<0.05 and r['server_requests']==10*r['concurrency']
subprocess.run(['python3','report.py'],check=True)
with open('all.csv',encoding='utf-8-sig') as f:
    head = next(csv.reader(f))
with open('confirmed.csv','w',encoding='utf-8-sig',newline='') as f:
    csv.writer(f).writerows([head,row])

env = json.loads(load(base/'env.json'))
overlay = env['D_OVERLAY']
subprocess.run(['python3','package_overlay.py',overlay],check=True)
hashes = overlay+'_hashes.json'
source = Path('source') / overlay
for rel,digest in json.loads(load(hashes)).items():
    inp = Path(overlay)/rel
    assert hashlib.sha256(inp.read_bytes()).hexdigest()==digest
    (source/rel).parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(inp,source/rel)

script = load(base/'serve_d_126.sh')
for flag in ('DecodeBenchConnector','"kv_role":"kv_both"','"startup_fill":true',
             '"synthetic_acceptance_length":4.0','/model_copy/Hy4-Channel-INT4-w4a8'):
    assert flag in script
assert env['D_K']=='5' and env['D_DP']=='8' and env['D_TP']=='2'
script = script[:script.index('\n',script.index('export PYTHONPATH='))+1] + script[script.index('profile_args=()'):]
exports = ['export '+k+'='+shlex.quote(v) for k,v in env.items() if not k.startswith('D_TUNE_')]
plans = 'lt72' if "parents[3]/'lt72'" in Path(overlay,'hcu_adapter/kernels/int8_scaled_mm_cpp.py').read_text() else 'lt_wide'
exports.append(f'test -d "$D_OVERLAY/vllm" && test -d {plans} && test -f "$D_MAP" || exit 1')
script = script.replace('python3 lease.py check\n[[ ${D_K:-5} == 5 ]] || exit 2\nexport HY4_D_1228_ROOT="$PWD"', '\n'.join(exports))
assert 'lease.py' not in script and 'HY4_D_1228_ROOT' not in script
manual = 'serve_'+name+'.sh'
Path(manual).write_text(script)
subprocess.run(['bash','-n',manual],check=True)
files = [service_log,'payloads.sha256',source,hashes,overlay+'_full.patch',env['D_MAP'],plans,manual,base,long,
         'restore.sh','bench_token_ids.py','sweep.py','lease.py','metrics.py','report.py',
         'verify_k5.py','check_pages44.py','waves.py','latency44.py','confirmed.csv','all.csv','long_pass.csv','results.jsonl',
         'logs/controller.log','logs/tune.log','logs/'+name+'.log','logs/'+r['label']+'.log']
if Path(overlay,'hcu_vllm_das/pair_rms.py').exists():
    files += ['libpair_rms.so','pair_rms.hip','build_pair.sh','logs/check_pair.log','logs/check_draft.log']
if Path(overlay,'hcu_vllm_das/peer6.py').exists():
    transport=Path(overlay,'hcu_vllm_das/peer6.py').read_text()
    num,=(n for n in ('6','9','10','11','12','14','16','17','18','19','20','21','25','32','35','36','37','39','40') if f'libpeer{n}.so' in transport)
    if num in ('19','20','21','25','32','35','36','37','39','40'):
        files += ['build_notify.py','verify_mailbox.py','build_peer19.py','route19.py','check_peer19.py']
    if num in ('20','21','25','32','35','36','37','39','40'):
        files += ['build_peer20.py','route20.py','check_peer20.py','build_stable.py']
    if overlay in ('joint72','side72','mix72','front72','frontmm72','jointmm72','ahead72','vocab72','short72','rapid72','return72','swift72','twin72','shard72','lead72'):
        files += ['build_stable72.py']
    route='route_split_send' if num=='37' else 'route19_shared' if num=='19' else 'route_test' if num=='6' else 'route'+num
    files += [f'libpeer{num}.so',f'peer{num}.hip',f'peer{num}.py',f'logs/check_peer{num}.log',f'logs/{route}.log']
if Path(overlay,'hcu_vllm_das/strided_rotary.py').exists():
    files += ['logs/retry_rotary.log','check_rotary.py','build_strided.py','strided_rotary.py']
if Path(overlay,'hcu_vllm_das/index_rotate.py').exists():
    files += ['logs/check_index3.log','check_index.py','build_index.py','index_rotate.py']
if Path(overlay,'hcu_vllm_das/ihc_prefetch.py').exists():
    files += ['apply_prefetch.py','ihc_prefetch.py','tune_ihc_prefetch.py','ihc_group.py']
    files += [f'logs/ihc_prefetch{m}.log' for m in (27,30,33)]
if overlay=='lean60':
    files += ['build_lean60.py','check_stream72.py','logs/check_stream72.log','check_text72.py','logs/check_text72.log','build_peer21.py','route21.py','logs/route22.log','enable_gate_hook.py','build_router_mm.py','logs/router_mm.log','tune_router_mm.py']
if Path(overlay,'hcu_vllm_das/tp_index.py').exists():
    files += ['libtp_index.so','tp_index.hip','tp_index.py','build_index_tp72.py',
              'probe_index_tp72.py','logs/probe_index_tp72.log','logs/ihc_prefetch36.log']
if Path(overlay,'hcu_vllm_das/cast36.py').exists():
    files += ['cast36.py','build_cast36.py','tune_cast36.py','logs/cast36.log']
if Path(overlay,'hcu_vllm_das/act36.py').exists():
    files += ['libact36.so','act36.hip','act36.py','build_act72.py','check_act36.py',
              'logs/check_act36.log','logs/build_act36.log']
if Path(overlay,'hcu_vllm_das/peer6.py').exists() and num=='37':
    files += ['build_split_send.py','check_peer37.py','route_split_send.py','logs/build_split_send.log','build_double72.py']
if Path(overlay,'hcu_vllm_das/peer6.py').exists() and num=='40':
    files += ['build_coreq72.py','light_modes36.py','logs/light_modes36.log','build_peer39.py','peer39.hip','peer39.py','route39.py','check_peer39.py']
if Path(overlay,'hcu_vllm_das/peer6.py').exists() and num in ('35','36','39','40'):
    files += [f'build_peer{num}.py',f'check_peer{num}.py',f'route{num}.py',f'logs/build_peer{num}.log']
tp = Path(overlay,'hcu_vllm_das/tp_quant.py')
if tp.exists() and 'libtp_row.so' in tp.read_text():
    files += ['build_return_overlay.py','logs/build_return_overlay.log','check_peer32.py','route32.py','route36.npy',
              'build_row72.py','tp_row.hip','tp_row.py','libtp_row.so','probe_row72.py','logs/probe_row72.log',
              'check_stream72.py','logs/check_stream72.log']
if env['D_MAP']=='wave72.json':
    files += ['check_wave72.py','fit_wave72.py','place_wave72.py','place72.py','logs/place_wave72.log','logs/fit_wave72.log']
if overlay=='lead72':
    files += ['build_lead72.py', 'route_lead.py', 'logs/route_lead.log', 'route36.npy']
if overlay in ('shard72','lead72'):
    files += ['build_shard72.py','shared_split72.py','tune_split36.py','logs/split36.log']
if overlay in ('twin72','shard72','lead72'):
    files += ['preflight_hybrid.sh','build_twin72.py','joint_qb.py','check_strided_q.py','logs/strided_q72.log','check_qviews72.py','logs/check_qviews72.log']
if overlay in ('swift72','twin72','shard72','lead72'):
    files += ['build_swift72.py','check_stream72.py','logs/check_stream72.log','build_wavesend.py','route25.py','build_vocab72.py','tune_head72.py','logs/head72.log','logs/head12.log']
if overlay in ('rapid72','return72','swift72','twin72','shard72','lead72'):
    files += ['build_rapid72.py','check_text72.py','logs/check_text72.log','build_peer21.py','route21.py','logs/route22.log']
if overlay=='short72':
    files += ['build_short72.py','build_peer21.py','check_peer21.py','route21.py','logs/route22.log']
if overlay in ('vocab72','short72'):
    files += ['build_vocab72.py','tune_head72.py','logs/head72.log','logs/head12.log']
if overlay in ('ahead72','vocab72','short72'):
    files += ['build_ahead72.py','logs/ihc_prefetch36.log']
if overlay in ('jointmm72','ahead72','vocab72','short72','rapid72','return72','swift72','twin72','shard72','lead72'):
    files += ['enable_gate_hook.py']
if overlay.startswith(('frontmm','jointmm','ahead72','vocab72','short72','rapid72','return72','swift72','twin72','shard72','lead72')):
    files += ['build_router_mm.py','logs/router_mm.log','tune_router_mm.py']
if overlay.startswith('front'):
    files += ['build_front.py','logs/route_front.log','route_front.py']
if overlay.startswith(('mix','front')):
    files += ['build_shared_tiles.py','logs/tune_shared.log']
if overlay.startswith(('side','mix','front')):
    files += ['route_side.py','build_side.py','logs/route_side.log','route30.npy','route33.npy','route36.npy']
elif 'start_hy4_aux' in Path(overlay,'vllm/model_executor/layers/fused_moe/runner/shared_experts.py').read_text():
    files += ['logs/route_aux.log','route_aux.py','build_aux60.py']
if 'const size_t reserve=' in Path(overlay,'hcu_adapter/kernels/int8_scaled_mm_cpp.cpp').read_text():
    files += ['build_reserve.py','check_reserve.py','logs/check_reserve.log']
if overlay=='return66':
    files += ['logs/check_reserve66.log']
if 'max_capture_handles=640;' in Path(overlay,'hcu_adapter/kernels/int8_scaled_mm_cpp.cpp').read_text():
    files += ['build_banks.py','check_banks.py','logs/check_banks.log']
if 'max_capture_handles=176;' in Path(overlay,'hcu_adapter/kernels/int8_scaled_mm_cpp.cpp').read_text():
    files += ['build_banks.py','build_focus.py','check_banks.py','logs/check_banks.log',f'logs/check_focus{overlay[-2:]}.log']
if Path(overlay,'hcu_vllm_das/tp_scatter.py').exists():
    files += ['libtp_scatter.so','tp_scatter.hip','tp_scatter.py','probe_tp_scatter.py','build_scatter.py','apply_scatter.py','logs/probe_tp_scatter.log']
    if num in ('20','21','25','32','35','36','37','39','40'):
        files += ['read_scatter.py','logs/scatter_wall.log']
if Path(overlay,'hcu_vllm_das/tp_quant.py').exists():
    files += ['libtp_quant.so','tp_quant.hip','tp_quant.py','probe_tp_quant.py','build_exchange.py','logs/quant_wall.log' if num in ('20','21','25','32','35','36','37','39','40') else 'logs/probe_tp_quant.log']
if overlay.endswith('72') and Path(overlay,'hcu_vllm_das/index_rotate.py').exists():
    files += ['build_wider.py','index72.py','rotate72.py','peer16cap72.py','logs/index72.log','logs/rotate72.log','logs/peer16cap72.log','logs/tune_gate72.log']
with tarfile.open('validated.tar.gz','w:gz') as tar:
    tar.add(record,arcname='confirmed.json')
    for item in files:
        tar.add(item)
print(row)
print(hashlib.sha256(Path('validated.tar.gz').read_bytes()).hexdigest())

