"""Measure fewer peer waits at fixed eight-expert reduction order."""
from pathlib import Path
import subprocess
for n,threads in [(22,256),(23,384),(24,192)]:
    blocks=768//threads
    s=Path("peer21.hip").read_text()
    for a,b in (("blockIdx.x/6, i=blockIdx.x%6*128",f"blockIdx.x/{blocks}, i=blockIdx.x%{blocks}*{threads}"),
                ("reduce<<<rows*6,128,",f"reduce<<<rows*{blocks},{threads},")):
        assert s.count(a)==1
        s=s.replace(a,b)
    Path(f"peer{n}.hip").write_text(s)
    for stem in ("peer","check_peer"):
        code=Path(stem+"21.py").read_text().replace("peer21",f"peer{n}")
        compile(code,stem,"exec")
        Path(f"{stem}{n}.py").write_text(code)
    subprocess.run(f"hipcc -std=c++17 -O3 --offload-arch=gfx938 -fPIC -shared -x hip peer{n}.hip -o libpeer{n}.so".split(),check=True)
s=Path("route21.py").read_text()
for a,b in [("import peer20,peer21","import peer20,peer21,peer22,peer23,peer24"),
            ("peer21.PeerGroup(group)]","peer21.PeerGroup(group),peer22.PeerGroup(group),peer23.PeerGroup(group),peer24.PeerGroup(group)]"),
            ("for j in (1,2):","for j in range(1,len(graphs)):"),
            ("samples=[[],[],[]]","samples=[[] for _ in graphs]"),
            ("range(9)","range(12)"),("range(3)","range(len(graphs))"),
            ("(t+repeat)%3","(t+repeat)%len(graphs)"),("route21.py","route22.py"),
            ("native/peer20/peer21 ms","native/peer20/peer21/peer22/peer23/peer24 ms")]:
    assert s.count(a)==1,a
    s=s.replace(a,b)
compile(s,'route22.py','exec')
Path('route22.py').write_text(s)
