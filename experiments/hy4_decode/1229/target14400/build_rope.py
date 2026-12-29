"""Run the Q projection and rotation together while the sparse indexer runs."""
from pathlib import Path
import shutil
import textwrap

root=Path("rope60")
shutil.copytree("dual60",root,symlinks=True,ignore=shutil.ignore_patterns("__pycache__"))
path=root/"hcu_vllm_das/models/hy4_standard/attention.py"
assert not path.is_symlink()
s=path.read_text()
i=s.index("        kv_c, k_pe = kv_lora.split",s.index('HY4 dual verified'))
j=s.index("        q = q.view",i)
k=s.index("        if llama_4_scaling",j)
routine="        def project_rotary(q, k_pe):\n"+textwrap.indent(s[j:k].rstrip(),"    ")+"\n            return q, k_pe\n\n"
s=s[:i]+"        if not indexed:\n"+textwrap.indent(s[i:j].rstrip(),"    ")+"\n            q, k_pe = project_rotary(q, k_pe)\n\n"+s[k:]
for a,b in [
("        kv_c_normed = None\n",routine+"        kv_c_normed = None\n"),
("baseline = self.q_b_proj(q_in)[0]","baseline = project_rotary(self.q_b_proj(q_in)[0], kv_lora[:, 512:].clone())"),
("                    q = self.q_b_proj(q_in)[0]\n","                    q, k_pe = project_rotary(self.q_b_proj(q_in)[0], kv_lora[:, 512:])\n"),
("q.record_stream(main)","q.record_stream(main)\n                    k_pe.record_stream(main)"),
("not q.equal(baseline)","not (q.equal(baseline[0]) and k_pe.equal(baseline[1]))"),
("HY4 dual verified","HY4 dual rotary verified"),
("Q projection overlap mismatch","Q/K rotary overlap mismatch")]:
    assert s.count(a)==1,a
    s=s.replace(a,b)
compile(s,str(path),"exec")
path.write_text(s)
