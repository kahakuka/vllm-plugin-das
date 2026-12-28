"""Apply DP prefill cadence to newly admitted DecodeBenchConnector requests."""
import difflib
from pathlib import Path
import shutil
from types import SimpleNamespace

rel = Path('vllm/v1/core/sched/scheduler.py')
old = (Path('qlm') / rel).read_text()
anchor = '''                request = request_queue.peek_request()
                request_id = request.request_id

                ready_to_schedule = self._handle_blocked_waiting_request(request)'''
assert old.count(anchor) == 1
test = '''defer_prefills
                    and request_queue is self.waiting
                    and request.num_computed_tokens == 0
                    and self.connector is not None
                    and self.vllm_config.kv_transfer_config.kv_connector == "DecodeBenchConnector"'''
new = old.replace(anchor, anchor.replace('                ready_to_schedule', f'''                # A synchronous KV hit leaves only one token. The ordinary
                # prefill gate below treats it as decode. Coalesce these new
                # requests at the DP boundary before querying the connector.
                if ({test}):
                    logger.info_once("HY4 aligned D admissions active")
                    break

                ready_to_schedule'''))
compile(new, str(rel), 'exec')

# Check the exact predicate against an aligned boundary, in-flight KV
# transfers, resumed requests, other connectors, and an absent connector.
cond = compile('(' + test + ')', str(rel), 'eval')
for defer_prefills in (False, True):
    for connector in ('DecodeBenchConnector', 'other', None):
        cfg = SimpleNamespace(kv_connector=connector) if connector else None
        self = SimpleNamespace(connector=connector, waiting=object(),
                               vllm_config=SimpleNamespace(kv_transfer_config=cfg))
        for queue in ('waiting', 'holding'):
            request_queue = self.waiting if queue == 'waiting' else object()
            for n in (0, 4):
                request = SimpleNamespace(num_computed_tokens=n)
                assert eval(cond) == ((defer_prefills, connector, queue, n) ==
                                      (True, 'DecodeBenchConnector', 'waiting', 0))
dest = Path('align44')
shutil.copytree('qlm', dest, symlinks=True, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
assert not (dest/rel).is_symlink()
(dest/rel).write_text(new)
Path('align44.patch').write_text(''.join(difflib.unified_diff(
    old.splitlines(True), new.splitlines(True), 'a/'+str(rel), 'b/'+str(rel))))
print('Verified 24 admission cases')

