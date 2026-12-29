"""Time complete decode iterations, including gaps, without synchronizing the stream."""
from pathlib import Path
import shutil

root=Path('gaps72')
shutil.copytree('joint72',root,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
p=root/'vllm/v1/worker/gpu/model_runner.py'
assert not p.is_symlink()
s=p.read_text()
def change(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
change('        self.step_timing = StepTimingCollector()', '''        self.step_timing = StepTimingCollector()
        self._gap_pending = []
        self._gap_events = None''')
a='            self.update_pp_decode_requests()'
change(a,'''            import os
            tick = torch.cuda.Event(enable_timing=True)
            tick.record()
            if self._gap_events is not None and len(self._gap_events) == 7:
                self._gap_pending.append((*self._gap_shape, self._gap_events + [tick]))
            self._gap_events = [tick]
            if len(self._gap_pending) >= 64 and self._gap_pending[47][-1][-1].query():
                with open(f"logs/gaps72/{os.getpid()}.log", "a") as out:
                    for nr, nt, events in self._gap_pending[:48]:
                        print(nr, nt, *(u.elapsed_time(v) for u,v in zip(events,events[1:])), file=out)
                del self._gap_pending[:48]
'''+a)
def stamp(n):
    return '\n'.join(' '*n+x for x in ('if self._gap_events is not None:',
           '    self._gap_events.append(torch.cuda.Event(enable_timing=True))',
           '    self._gap_events[-1].record()'))
a='        self.step_timing.forward_start()'
change(a,a+'''
        if not dummy_run:
            self._gap_shape = (len(input_batch.req_ids), input_batch.num_tokens)
        else:
            self._gap_events = None
'''+stamp(8))
for a in ['        self.kv_connector.finish_forward()',
          '        sampler_output, num_sampled, num_rejected = self.sample(',
          '        if self.pp_handler is not None:\n            # Broadcast to non-last PP ranks',
          '            with use_workspace_lane(self._draft_workspace_lane):\n                draft_tokens = self.speculator.propose(',
          '            if num_spec_tokens < self.num_speculative_steps:']:
    change(a,stamp(len(a)-len(a.lstrip()))+'\n'+a)
compile(s,str(p),'exec')
p.write_text(s)
