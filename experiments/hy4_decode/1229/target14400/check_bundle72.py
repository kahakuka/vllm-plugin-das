"""Check the library closure of a candidate before its ten-wave qualification."""
from pathlib import Path
import re
import sys

src=Path('finalize15.py').read_text()
deps=src[src.index("if Path(overlay,'hcu_vllm_das/pair_rms.py')"):src.index('with tarfile.open(')]
for overlay in sys.argv[1:]:
    assert Path(overlay).is_dir()
    env={'D_MAP':'tiles48.json'}
    files=[]
    exec(deps)
    missing=[p for p in files if not Path(p).is_file()]
    assert not missing,missing
    libs=set()
    for p in (Path(overlay)/'hcu_vllm_das').glob('*.py'):
        libs.update(re.findall(r'lib(?:tp_|peer|pair_|act)[a-z_0-9]+\.so',p.read_text()))
    assert libs and libs.issubset(files),libs-set(files)
    print(overlay,len(files),sorted(libs))
