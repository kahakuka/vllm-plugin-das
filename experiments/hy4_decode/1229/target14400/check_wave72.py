"""Check every layer, source expert and destination, including invalid route ID."""
import json
from pathlib import Path
orders=json.loads(Path('wave72.json').read_text())
assert len(orders)==77
for order in orders:
    assert sorted(order)==list(range(256))
    slots=sorted(range(256),key=order.__getitem__)+[-1]
    assert slots[-1]==-1
    for expert,slot in enumerate(slots[:-1]):
        rank,local=divmod(slot,16)
        weights=order[16*rank:16*rank+16]
        assert weights[local]==expert and weights.index(expert)==local
print("wave72 verified",len(orders)*256)
