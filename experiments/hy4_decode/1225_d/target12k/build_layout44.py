"""Benchmark alternative layouts of the D576 attention partial output."""
from pathlib import Path
import difflib

root = Path("qlm/hcu_vllm_das")
partial = (root / "block_mla.py").read_text().split("def fused(")[0]
merge = (root / "merge2.py").read_text()
merge = merge[merge.index("@triton.jit"):]


def change(src, before, after):
    assert src.count(before) == 1
    return src.replace(before, after)


partial = change(partial, "REUSE:tl.constexpr):", "REUSE:tl.constexpr, GROUP:tl.constexpr):")
partial = change(partial, "tl.store(V+p*16384+h[:,None]*512+cols[None,:],out)",
                 """offset = p//GROUP*(32*GROUP) + h*GROUP + p%GROUP
        tl.store(V+offset[:,None]*512+cols[None,:],out)""")
merge = change(merge, "HEAD_FIRST: tl.constexpr):", "HEAD_FIRST: tl.constexpr, GROUP: tl.constexpr):")
merge = change(merge, "    v = tl.load(V + i[:, None]", """    part = row * PARTS + tl.arange(0, PARTS)
    offset = part // GROUP * (32 * GROUP) + head * GROUP + part % GROUP
    v = tl.load(V + offset[:, None]""")
# Every vector is written exactly once and read by the matching head.
for group in (1, 2, 4, 8, 16, 32):
    offsets = [p//group*(32*group) + h*group + p%group
               for p in range(44*32) for h in range(32)]
    assert sorted(offsets) == list(range(44*32*32))
    for row in range(44):
        for head in range(32):
            for j in range(32):
                i = row*32 + j
                assert offsets[i*32 + head] == row*1024 + j//group*32*group + head*group + j%group

code = partial + merge
compile(code, "layout44.py", "exec")
Path("layout44.py").write_text(code)
print("Verified 6 partial-output layouts across 44 x 32 x 32 vectors")

p = Path("serve_d_126.sh")
old = p.read_text()
assert "D_TUNE_MLA44" not in old
new = change(old, "profile_args=()", """if [[ ${D_TUNE_MLA44:-0} == 1 ]]; then
  HIP_VISIBLE_DEVICES=3 VLLM_PLUGINS=none HCU_ADAPTER_HOST=none python3 -u tune_mla44.py >logs/tune_mla44.log 2>&1 || echo "See logs/tune_mla44.log"
  python3 lease.py check
fi
profile_args=()""")
Path("mla44_hook.patch").write_text("".join(difflib.unified_diff(
    old.splitlines(True), new.splitlines(True), "a/" + str(p), "b/" + str(p))))
tmp = p.with_suffix(".tmp")
tmp.write_text(new)
tmp.chmod(p.stat().st_mode)
tmp.replace(p)

