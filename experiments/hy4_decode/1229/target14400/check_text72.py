"""Compare HY4 original position builder with actual V2 UVA slot reads and reuse."""
import json
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter
import torch
from vllm.v1.worker.gpu.mm.rope import RopeState
from hcu_vllm_das.models.hy4_standard.mrope import build_mrope_positions
from hcu_vllm_das.models.hy4_standard.d576_model_state import HYV4D576ModelState as State
from vllm.v1.worker.gpu.model_states.default import DefaultModelState as Base

assert 'rapid72' in State.add_request.__code__.co_filename
rope=RopeState(3,12,72,131072,torch.device('cuda'))
def original(tokens,features):
    assert not features
    return build_mrope_positions(None,tokens,[],[])
state=SimpleNamespace(rope_state=rope,prompt_embeds_state=None,model=SimpleNamespace(get_mrope_input_positions=original))
data=SimpleNamespace(mm_features=[],prefill_token_ids=None)
for i in range(609):
    tokens=json.loads(Path(f'payloads/{i}').read_bytes())['prompt']
    assert len(tokens)==122112
    data.prefill_token_ids=tokens
    slot=i%12
    State.add_request(state,slot,data)
    rope.apply_staged_writes()
    expected,delta=original(tokens,[])
    actual=rope.read_prefill_positions(slot,len(tokens)).cpu()
    assert torch.equal(actual,expected) and delta==rope.prefill_delta.np[slot]==0
for n in (0,1,7,122111,131072,3):
    data.prefill_token_ids=[1]*n
    State.add_request(state,3,data)
    rope.apply_staged_writes()
    assert torch.equal(rope.read_prefill_positions(3,n).cpu(),original(data.prefill_token_ids,[])[0])
data.prefill_token_ids=tokens
for fn in (Base.add_request,State.add_request):
    for repeat in range(4):
        torch.cuda.synchronize()
        start=perf_counter()
        for i in range(12):fn(state,i,data)
        rope.apply_staged_writes()
        torch.cuda.synchronize()
        elapsed=perf_counter()-start
        print(fn.__qualname__,elapsed*1000)
        for i in range(12):assert torch.equal(rope.read_prefill_positions(i,122112).cpu(),expected)
print('verified 609 prompts, 6 boundary lengths, 12 reused UVA slots')
