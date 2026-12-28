from pathlib import Path
import difflib
import subprocess


def change(s, old, new):
    assert s.count(old) == 1, old
    return s.replace(old, new)


s = Path("qlm/hcu_vllm_das/block_mla.py").read_text().split("def fused(")[0]
s = change(s, "REUSE:tl.constexpr", "KEEP:tl.constexpr, GROUP:tl.constexpr")
s = change(s, "    p=tl.program_id(0)", """    pid=tl.program_id(0)
    p=(pid//(GROUP*32))*(GROUP*32)+(pid%GROUP)*32+(pid//GROUP)%32""")
s = change(s, "if REUSE:\n            keys", "if j >= 512//D-KEEP:\n            keys")
s = change(s, "if REUSE:\n            value=keys[512//D-1-i]",
           "if i < KEEP:\n            value=keys[KEEP-1-i]")
for g in (1, 2, 4, 11, 44):
    ids = range(44*32)
    assert sorted(i//(g*32)*(g*32)+i%g*32+i//g%32 for i in ids) == list(ids)
for keep in range(9):
    keys = [j for j in range(8) if j >= 8-keep]
    assert [keys[keep-1-i] if i < keep else 7-i for i in range(8)] == list(range(7,-1,-1))
compile(s, "resident44.py", "exec")
Path("resident44.py").write_text(s)
p = Path("serve_d_126.sh")
old = p.read_text()
if "D_TUNE_RESIDENT44" not in old:
    new = change(old, "profile_args=()", """if [[ ${D_TUNE_RESIDENT44:-0} == 1 ]]; then
  HIP_VISIBLE_DEVICES=3 VLLM_PLUGINS=none HCU_ADAPTER_HOST=none python3 -u tune_resident44.py >logs/tune_resident44.log 2>&1 || echo "See logs/tune_resident44.log"
  python3 lease.py check
fi
profile_args=()""")
    tmp = p.with_suffix(".tmp")
    tmp.write_text(new)
    subprocess.run(["bash", "-n", str(tmp)], check=True)
    Path("resident44_hook.patch").write_text("".join(difflib.unified_diff(
        old.splitlines(True), new.splitlines(True), "a/" + str(p), "b/" + str(p))))
    tmp.chmod(p.stat().st_mode)
    tmp.replace(p)
