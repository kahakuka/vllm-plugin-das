"""Fuse shared output with EP16 finish only in the HY4 sequence parallel runner."""
from pathlib import Path
import shutil,sys
root=Path('sum72')
assert sys.argv[1] in ('blend72','mergecast72')
shutil.copytree(sys.argv[1],root,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
p=root/'hcu_vllm_das/peer6.py'
assert not p.is_symlink()
s=p.read_text()
assert 'libpeer32.so' in s
ref=Path('peer35.py').read_text()
s=s.replace('libpeer32.so','libpeer35.so').replace('lib.finish.argtypes=[P,I,I]+[P]*4','lib.finish.argtypes=[P,I,I]+[P]*4\n        lib.finish_shared.argtypes=[P,I,I]+[P]*5')
assert s.split('    def combine(')[1] == Path('peer32.py').read_text().split('    def combine(')[1]
assert 'lib.finish_shared.argtypes' in s
p.write_text(s[:s.index('    def combine(')]+ref[ref.index('    def combine('):])
base=root/'vllm/model_executor/layers/fused_moe'
p=base/'runner/moe_runner.py'
assert not p.is_symlink()
s=p.read_text()
mark='        # Needed for string -> MoERunner'
assert s.count(mark)==1
s=s.replace(mark,'''        self._sum_in_op = (
            type(shared_experts).__name__ == "HYV4FeedForward"
            and moe_config.is_sequence_parallel and not enable_dbo
            and routed_scaling_factor == 1.0 and routed_output_transform is None
            and moe_config.pcp_size == 1 and moe_config.hidden_dim == 6144
        )
        if self._sum_in_op:
            self._shared_experts._sum_in_op = True
            self._shared_experts._ep_added = False

'''+mark)
assert s.count('            result = shared_output + fused_output')==1
s=s.replace('            result = shared_output + fused_output','            result = fused_output if self._sum_in_op else shared_output + fused_output')
mark='            assert shared_output is not None\n            return shared_output, hidden_states'
assert s.count(mark)==1
s=s.replace(mark,'''            assert shared_output is not None
            if self._sum_in_op:
                assert isinstance(hidden_states, torch.Tensor)
                assert shared_output.shape == hidden_states.shape
                if self._shared_experts._ep_added:
                    self._shared_experts._ep_added = False
                else:
                    hidden_states = shared_output + hidden_states
            return shared_output, hidden_states''')
p.write_text(s)
p=base/'modular_kernel.py'
assert not p.is_symlink()
s=p.read_text()
mark='                    hook()\n\n            receiver()\n            if getattr(shared_experts, "_split_checked", False):'
assert s.count(mark)==1
s=s.replace(mark,'''                    if (getattr(shared_experts, "_sum_in_op", False)
                            and hasattr(hook, "add_shared")
                            and shared_experts._split_checked
                            and shared_experts._output[0] is not None
                            and output.shape == (36, 6144)):
                        shared = shared_experts._output[0]
                        assert not shared_experts._ep_added
                        if torch.cuda.is_current_stream_capturing():
                            hook.add_shared(shared)
                        else:
                            hook()
                            expected_sum = shared + output
                            hook.add_shared(shared)
                            if not torch.equal(output, expected_sum):
                                raise RuntimeError("HY4 EP16 shared addition mismatch")
                            logger.info_once("HY4 EP16 shared addition verified 36")
                        shared_experts._ep_added = True
                    else:
                        hook()

            receiver()
            if getattr(shared_experts, "_split_checked", False):''')
p.write_text(s)
