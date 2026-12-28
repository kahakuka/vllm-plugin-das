"""Prefer the existing event-synchronized shared FFN stream on TP2 HY4."""
from pathlib import Path
import ast
import difflib
from shutil import copytree, ignore_patterns
from types import SimpleNamespace as NS

rel = Path("vllm/model_executor/layers/fused_moe/runner/shared_experts.py")
old = (Path("oddlt") / rel).read_text()
anchor = "        if self._mk_can_overlap_shared_experts():"
assert old.count(anchor) == 1
new = old.replace(anchor, '''        # The replicated HY4 FFN uses local projections only. The runner
        # joins its event before reading the result or advancing to the next layer.
        if (not self.enable_dbo and self._stream is not None
                and 0 < hidden_states.shape[0] <= min(24, envs.VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD)
                and hidden_states.shape[-1] == 6144
                and type(self._layer).__name__ == "HYV4FeedForward"
                and self._layer.gate_up_proj.tp_size == self._layer.down_proj.tp_size == 1
                and not self._layer.down_proj.reduce_results
                and self._mk_can_overlap_shared_experts()):
            logger.info_once("HY4 replicated shared FFN using runner auxiliary stream")
            return SharedExpertsOrder.MULTI_STREAM_OVERLAPPED

''' + anchor)
compile(new, str(rel), "exec")

# Execute the real selection method without importing torch or using the GPUs.
tree = ast.parse(new)
method = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
              and n.name == "_determine_shared_experts_order")
order = NS(NO_OVERLAP=0, MK_INTERNAL_OVERLAPPED=1, MULTI_STREAM_OVERLAPPED=2)
ctx = dict(SharedExpertsOrder=order, torch=NS(Tensor=object),
           envs=NS(VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=256),
           logger=NS(info_once=lambda *args: None))
exec(compile(ast.Module([method], []), str(rel), "exec"), ctx)
ffn = type("HYV4FeedForward", (), {})()
ffn.gate_up_proj = NS(tp_size=1)
ffn.down_proj = NS(tp_size=1, reduce_results=False)
runner = NS(_layer=ffn, enable_dbo=False, _stream=object(),
            _disable_shared_experts_overlap=False, _mk_can_overlap_shared_experts=lambda: True)
def select(rows):
    return ctx[method.name](runner, NS(shape=(rows, 6144)))

assert [select(m) for m in (0, 1, 20, 22, 24, 25)] == [1, 2, 2, 2, 2, 1]
for obj, key, val, expected in [
    (runner, "_disable_shared_experts_overlap", True, 0),
    (runner, "enable_dbo", True, 1), (runner, "_stream", None, 1),
    (ffn.down_proj, "reduce_results", True, 1), (ffn.gate_up_proj, "tp_size", 2, 1),
    (ffn.down_proj, "tp_size", 2, 1), (runner, "_layer", object(), 1),
]:
    previous = getattr(obj, key)
    setattr(obj, key, val)
    assert select(22) == expected
    setattr(obj, key, previous)
copytree("oddlt", "sharedlt", symlinks=True, ignore=ignore_patterns("__pycache__", "*.pyc"))
(Path("sharedlt") / rel).write_text(new)
Path("sharedlt.patch").write_text("".join(difflib.unified_diff(
    old.splitlines(True), new.splitlines(True), f"a/{rel}", f"b/{rel}")))
print("Verified 13 routing conditions using the patched runner.")
