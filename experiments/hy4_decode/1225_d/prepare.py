from bench_token_ids import *
source=next(Path('../1216/best_d/datasets').glob('*replay200.jsonl'))
assert hashlib.sha256(source.read_bytes()).hexdigest()=='669598eaf5fe0b003f85fd066a91cc273afe63c6db937c126cf01eda7439c2e2'
data=Path('payloads')
data.mkdir(exist_ok=True)
rows=payloads(source,200,1078,0)[1078]
for i,body in enumerate(rows):
    assert len(json.loads(body)['prompt'])==122112
    (data/str(i)).write_bytes(body)
print(len(rows),len(set(rows)))
(data/'ready').write_text(json.dumps([hashlib.sha256(x).hexdigest() for x in rows]))
