"""Test vLLM's existing batch-sharded sampler with HY4's TP-local vocabulary."""
import difflib
from pathlib import Path
from shutil import copytree, ignore_patterns
from types import SimpleNamespace

base = Path('qlm')
native = (base/'vllm/models/hy_v4/amd/model.py').read_text()
assert 'logits = self.logits_processor(self.lm_head, hidden_states)' in native
assert '--enable-batch-sharded-sampling' in (base/'vllm/engine/arg_utils.py').read_text()
assert 'if skip_gather:' in (base/'vllm/model_executor/layers/logits_processor.py').read_text()
copytree(base, 'shard44', symlinks=True, ignore=ignore_patterns('__pycache__', '*.pyc'))
patch = []

def change(path, before, after):
    old = path.read_text()
    assert old.count(before) == 1
    new = old.replace(before, after)
    if path.suffix == '.py':
        compile(new, str(path), 'exec')
    patch.extend(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                      'a/'+str(path), 'b/'+str(path)))
    path.write_text(new)

method = '''def compute_logits_local(self, hidden_states):
    lm = self.language_model
    logits = lm.logits_processor(lm.lm_head, hidden_states, skip_gather=True)
    if getattr(lm.config, "soft_logits_capping", False):
        cap = lm.config.soft_logits_capping_logits
        logits = cap * torch.nn.functional.tanh(logits / cap)
    return logits
'''

# Exercise the actual method on CPU, including optional HY4 soft capping.
import math
torch = SimpleNamespace(nn=SimpleNamespace(functional=SimpleNamespace(tanh=math.tanh)))
exec(method)
for cap in (False, True):
    for rank in (0, 1):
        def local(head, hidden, *, skip_gather):
            assert skip_gather
            return head * hidden
        lm = SimpleNamespace(lm_head=rank+1, logits_processor=local,
                             config=SimpleNamespace(soft_logits_capping=cap,
                                                   soft_logits_capping_logits=2.))
        val = compute_logits_local(SimpleNamespace(language_model=lm), 3.)
        x = (rank + 1) * 3.
        assert val == (2. * math.tanh(x / 2.) if cap else x)

model = Path('shard44/hcu_vllm_das/models/hy4_standard/vl_model.py')
anchor = '    def get_model_state_cls(self):'
change(model, anchor, ''.join('    '+line for line in method.splitlines(True))+'\n'+anchor)
shell = Path('serve_d_126.sh')
anchor = 'exec vllm serve '
change(shell, anchor, '''if [[ ${D_SHARD_SAMPLE:-0} == 1 ]]; then
  profile_args+=(--enable-batch-sharded-sampling)
fi
''' + anchor)
Path('shard44.patch').write_text(''.join(patch))

