"""Report actual graph routing once for each long-decode projection."""
from pathlib import Path
import sys

path = Path(sys.argv[1])/'hcu_adapter/kernels/int8_scaled_mm_cpp.py'
assert not path.is_symlink()
source = path.read_text()
anchor = "        if result and plan and not capturing:"
assert source.count(anchor)==1
source = source.replace(anchor, '''        if capturing and m in (54, 60, 66) and (n,k) in ((10816,6144),(6144,8192)):
            from vllm.logger import init_logger
            init_logger('vllm.hy4.proj').info_once(f'HY4 graph projection {key} hipBLASLt={result}')
'''+anchor)
compile(source,str(path),'exec')
path.write_text(source)
