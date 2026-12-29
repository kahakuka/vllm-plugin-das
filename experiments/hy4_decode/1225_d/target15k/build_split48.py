"""Split the two local shared projections across the two existing DeepEP waits."""
from pathlib import Path
import difflib
import shutil

base = Path('fast48')
out = Path('split48')
shutil.copytree(base, out, symlinks=True, ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
moe = Path('vllm/model_executor/layers/fused_moe')
patch = []


def write(path, changes):
    src = (base/path).read_text()
    dst = src
    for old,new in changes:
        assert dst.count(old) == 1, old
        dst = dst.replace(old,new)
    compile(dst, str(path), 'exec')
    (out/path).write_text(dst)
    patch.extend(difflib.unified_diff(src.splitlines(True),dst.splitlines(True),
                                     'a/'+str(path),'b/'+str(path),n=0))


write(moe/'runner/shared_experts.py', [
('        self._layer = layer', '''        self._layer = layer
        self._split_gate = None
        self._split_checked = False'''),
('    def maybe_forward_async(', '''    def check_hy4_gate(self, x):
        layer = self._layer
        if (self.enable_dbo or x is None or x.shape != (24, 6144)
                or x.dtype != torch.bfloat16 or type(layer).__name__ != "HYV4FeedForward"
                or layer.gate_up_proj.tp_size != 1 or layer.down_proj.tp_size != 1
                or layer.down_proj.reduce_results
                or self._determine_shared_experts_order(x) != SharedExpertsOrder.MK_INTERNAL_OVERLAPPED):
            return
        if not self._split_checked:
            if torch.cuda.is_current_stream_capturing():
                return
            # Use this layer's own weights and the adapter's fused activation.
            test = torch.arange(x.numel(), device=x.device).view_as(x)
            test = ((test % 127 - 63) / 64.).to(x.dtype)
            expected = layer(test).clone()
            gate, _ = layer.gate_up_proj(test)
            actual, _ = layer.down_proj(layer.act_fn(gate))
            if not torch.equal(actual, expected):
                raise RuntimeError("HY4 shared gate mismatch")
            self._split_checked = True
            logger.info_once("HY4 K5 shared projection verified")
        return True

    def start_hy4_gate(self, x):
        layer = self._layer
        assert self._split_gate is None
        self._split_gate, _ = layer.gate_up_proj(x)
        if torch.cuda.is_current_stream_capturing():
            logger.info_once("HY4 K5 shared gate in dispatch capture")

    def maybe_forward_async('''),
('        self._output[self._output_idx] = self._layer(shared_experts_input)', '''        if self._split_gate is None:
            self._output[self._output_idx] = self._layer(shared_experts_input)
        else:
            assert order == SharedExpertsOrder.MK_INTERNAL_OVERLAPPED
            gate, self._split_gate = self._split_gate, None
            self._output[self._output_idx], _ = self._layer.down_proj(self._layer.act_fn(gate))''')])
write(moe/'modular_kernel.py', [
('        apply_router_weight_on_input: bool,\n    ) -> tuple[\n        torch.Tensor,\n        torch.Tensor | None,\n        ExpertTokensMetadata | None,\n        torch.Tensor,\n        torch.Tensor,\n    ]:\n        """The _prepare', '''        apply_router_weight_on_input: bool,
        shared_experts=None,
        shared_input=None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        ExpertTokensMetadata | None,
        torch.Tensor,
        torch.Tensor,
    ]:
        """The _prepare'''),
('            prepare_ret = self.prepare_finalize.prepare_async(', '''            split = (not dbo_enabled() and shared_experts is not None
                     and global_num_experts == 256
                     and type(self.prepare_finalize).__name__ == "HcuCTLLPrepareAndFinalize"
                     and shared_experts.check_hy4_gate(shared_input))
            prepare_ret = self.prepare_finalize.prepare_async('''),
('                    hook()\n\n            (\n                a1q,', '''                    if split:
                        shared_experts.start_hy4_gate(shared_input)
                    hook()

            (
                a1q,'''),
('            apply_router_weight_on_input,\n        )\n\n        # Stash the original', '''            apply_router_weight_on_input,
            shared_experts,
            shared_experts_input,
        )

        # Stash the original'''),
('            receiver()\n\n        return output\n\n    def apply(', '''            receiver()
            if getattr(shared_experts, "_split_checked", False):
                assert shared_experts._split_gate is None
                if (shared_experts_input is not None and shared_experts_input.shape == (24, 6144)
                        and not torch.cuda.is_current_stream_capturing()):
                    expected = shared_experts._layer(shared_experts_input)
                    if not torch.equal(shared_experts._output[0], expected):
                        raise RuntimeError("HY4 interleaved shared projection mismatch")
                    logger.info_once("HY4 K5 shared gate verified after combine")

        return output

    def apply(''')])
Path('split48.patch').write_text(''.join(patch))
