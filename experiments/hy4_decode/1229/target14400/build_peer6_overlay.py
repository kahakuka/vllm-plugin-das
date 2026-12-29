"""Enable split EP16 only for the validated HY4 TP2 target, leaving the draft path intact."""
from pathlib import Path
import shutil
import sys
import json

def edit(rel,before,after):
    path=root/rel
    assert not path.is_symlink()
    s=path.read_text()
    assert s.count(before)==1
    s=s.replace(before,after)
    compile(s,str(path),'exec')
    path.write_text(s)

src,name=sys.argv[1:]
root=Path(name)
assert root.name==name and not root.exists()
assert src in ('high66','dual54','forward54')
for log in ('check_ep16_v4','check_peer6'):
    lines=Path(f'logs/{log}.log').read_text().splitlines()
    assert 'verified EP16' in lines
    if log=='check_peer6':
        tests=[s for s in lines if s.startswith('16 ranks ')]
        assert len(tests)==8 and all('errors [0, 0, 0]' in t for t in tests)
prefix='verified 16 ranks, 154 layers, native/peer5/peer6 ms '
row,=(s for s in Path('logs/route_test.log').read_text().splitlines() if s.startswith(prefix))
measurements=json.loads(row[len(prefix):])
assert len(measurements)==2
for native,peer5,peer6 in measurements:
    assert peer6 < native and peer6 < peer5
shutil.copytree(src,root,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
shutil.copy2('peer6.py',root/'hcu_vllm_das/peer6.py')
line='    if _standard_target_supported(cfg, moe, quant, prepare):'
edit('hcu_vllm_das/hy4_ll_experts.py',line,line+'''
        if capacity in (48,54,60):
            from .peer6 import PeerGroup
            buf = prepare.buffer
            if not hasattr(buf, 'hy4_peer'):
                buf.hy4_peer = PeerGroup(buf.group)
                logger.info_once(f'HY4 EP16 IPC enabled cap={capacity}')
            prepare.hy4_peer = buf.hy4_peer''')
rel='hcu_vllm_das/moe/ct_w4a8_prepare.py'
line='        if self.reset_before_dispatch:'
edit(rel,line,'''        if hasattr(self, 'hy4_peer'):
            assert not apply_router_weight_on_input and num_experts == 256
            received, counts, handle, hook = self.hy4_peer.dispatch(
                a1.contiguous(), ids.long().contiguous(), self.max_tokens_per_rank)
            self.handles[dbo_current_ubatch_id()] = handle
            q, scale = received
            return hook, lambda: (q, scale, mk.ExpertTokensMetadata(counts, None), None, None)
'''+line)
line='        _, _, recv_hook = self.buffer.low_latency_combine('
edit('vllm/model_executor/layers/fused_moe/prepare_finalize/deepep_ll.py',line,'''        if hasattr(self, 'hy4_peer'):
            recv = self.hy4_peer.combine(
                fused_expert_output, combine_topk_ids.long().contiguous(),
                combine_topk_weights.contiguous(), handle, output)
            if do_recv_hook:
                return recv, lambda: None
            recv()
            return None, lambda: None
'''+line)
line='''            for _, handle in self.handle_cache._cache.items():
                handle.destroy()'''
rel='vllm/distributed/device_communicators/all2all.py'
p=root/rel
s=p.read_text()
assert not p.is_symlink() and s.index(line)<s.index('class DeepEPHT')
s=s.replace(line,line.replace('                handle.destroy()', '''                if hasattr(handle, 'hy4_peer'):
                    handle.hy4_peer.close()
                handle.destroy()'''),1)
compile(s,rel,'exec')
p.write_text(s)
