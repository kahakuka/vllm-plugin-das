"""Shard odd uniform TP2 decode batches and preserve logical request order."""
from pathlib import Path
from shutil import copytree, ignore_patterns
import difflib

def shard_bounds(batch, rank):
    start = rank * (batch // 2)
    return start, start + (batch + 1) // 2

def check_layout():
    for batch in range(2, 13):
        rows = list(range(4 * batch))
        parts = []
        for rank in (0, 1):
            start, stop = shard_bounds(batch, rank)
            parts.append(rows[4 * start:4 * stop])
        assert len(parts[0]) == len(parts[1])
        assert parts[0] + parts[1][4 * (batch % 2):] == rows

check_layout()
name = Path("vllm/model_executor/layers/sparse_attn_indexer.py")
base = (Path("wide") / name).read_text()
code = base
for old, new in [
    ("batch_size >= 2 and batch_size % 2 == 0 and next_n == 4",
     "batch_size >= 2 and (batch_size % 2 == 0 or batch_size >= 5) and next_n == 4"),
    ("block = slice(start, start + batch_size // 2)",
     """# Equal sized collectives on both ranks. For odd batches only
                # the boundary request is computed twice.
                stop = start + (batch_size + 1) // 2
                block = slice(start, stop)"""),
    ("(start + batch_size // 2) * next_n]", "stop * next_n]"),
    ("full_indices.copy_(tensor_model_parallel_all_gather(topk_indices, 0))",
     """gathered = tensor_model_parallel_all_gather(topk_indices, 0)
            if batch_size % 2:
                full_indices[:num_rows].copy_(gathered[:num_rows])
                full_indices[num_rows:].copy_(gathered[num_rows + next_n:])
            else:
                full_indices.copy_(gathered)"""),
]:
    assert code.count(old) == 1, old
    code = code.replace(old, new)
compile(code, str(name), "exec")
copytree("wide", "odd", symlinks=True, ignore=ignore_patterns("__pycache__", "*.pyc"))
(Path("odd") / name).write_text(code)
Path("odd.patch").write_text("".join(difflib.unified_diff(
    base.splitlines(True), code.splitlines(True), f"a/{name}", f"b/{name}")))
print("Odd and even TP2 layouts verified for 2..12 sequences, 4 rows each.")
