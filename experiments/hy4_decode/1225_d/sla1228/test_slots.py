import asyncio
import tempfile
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
from contextlib import redirect_stdout
import io
import bench_token_ids as bench

class Metrics:
    def get(self, url):
        return self
    async def __aenter__(self):
        return self
    async def __aexit__(self,*args):
        pass
    def raise_for_status(self):
        pass
    async def text(self):
        return ''

async def test(c):
    active=Counter()
    maximum=Counter()
    received=[]
    async def fake(session,endpoint,body,index,pin,rank):
        assert body==index
        received.append(index)
        active[rank]+=1
        maximum[rank]=max(maximum[rank],active[rank])
        for _ in range(index%7):
            await asyncio.sleep(0)
        active[rank]-=1
        return dict(prompt_tokens=122112,completion_tokens=1078,ttft_ms=1,generation_ms=26925)
    bench.issue=fake
    with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
        args=SimpleNamespace(endpoint='',out=Path(folder),pin_dp=True,fixed_slots=True,offset=0)
        await bench.phase(Metrics(),args,range(c*10),c,1078,'bench')
    assert maximum==Counter(i%16 for i in range(c))
    assert sorted(received)==list(range(c*10))
    print(c, 'OK')
if __name__=='__main__':
    for c in [40,44,46,48,52,64]:
        asyncio.run(test(c))
