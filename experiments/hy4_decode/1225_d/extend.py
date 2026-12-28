from bench_token_ids import *
from lease import check
check()
src=Path('../1218_1/best_tpm/datasets/hy4official_410.jsonl')
data=Path('payloads')
known=set(json.loads((data/'ready').read_text()))
prefix=json.loads((data/'0').read_bytes())['prompt'][:PREFIX_LEN]
rows=payloads(src,410,1078,0)[1078]
extra=[]
for raw in rows:
    check()
    obj=json.loads(raw)
    assert len(obj['prompt'])==INPUT_LEN
    obj['prompt'][:PREFIX_LEN]=prefix
    body=json.dumps(obj,separators=(",", ":")).encode()
    d=hashlib.sha256(body).hexdigest()
    if d in known: continue
    (data/str(len(known))).write_bytes(body)
    known.add(d)
    extra.append(d)
assert len(known)>=400
(data/'extra.json').write_text(json.dumps(dict(file=str(src),sha256=hashlib.sha256(src.read_bytes()).hexdigest(),extra=extra)))
print('Unique inputs',len(known))
