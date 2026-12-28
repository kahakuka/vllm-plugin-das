"""Compare all stream fragments for long prompts with and without ByteLevel priming."""
import json
from pathlib import Path
from runpy import run_path
from statistics import median
from time import perf_counter
from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream

choose = run_path('wide/hcu_vllm_das/hy4_detokenizer.py')['choose_prompt_tail']
tok = Tokenizer.from_file('/model_copy/Hy4-Channel-INT4-w4a8/tokenizer.json')
cost = [[], []]
kept = []
for i in range(0, 609, 19):
    ids = json.loads(Path(f'payloads/{i}').read_bytes())['prompt']
    assert len(ids) == 122112
    test = ids[-128:]
    streams = []
    for use_tail in (False, True):
        t0 = perf_counter()
        stream = DecodeStream(ids=ids, skip_special_tokens=True)
        if use_tail:
            tail = choose(tok, ids, True)
            kept.append(len(tail))
            if tail is not ids:
                stream = DecodeStream(ids=tail, skip_special_tokens=True)
        fragments = [stream.step(tok, test[0])]
        cost[use_tail].append(1000 * (perf_counter() - t0))
        fragments.extend(stream.step(tok, token) for token in test[1:])
        streams.append(fragments)
    assert streams[0] == streams[1], i
print('prompts',len(kept),'fragments',128*len(kept),'tail lengths',sorted(set(kept)),
      'baseline_ms',median(cost[0]),'tail_ms',median(cost[1]))
