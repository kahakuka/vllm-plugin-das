"""Allow piecewise and full decode graphs to coexist, retaining graph ownership."""
from pathlib import Path
import shutil
import sys
src,dst=sys.argv[1:]
assert src in ('reserve60','return60','return66') and Path(dst).name==dst
assert 'verified graph reserve' in Path('logs/check_reserve.log').read_text()
shutil.copytree(src,dst,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
cpp=Path(dst)/'hcu_adapter/kernels/int8_scaled_mm_cpp.cpp'
assert not cpp.is_symlink()
s=cpp.read_text()
assert s.count('max_capture_handles=128;')==1 and 'const size_t reserve=' in s
# Up to three long shapes, two graph modes, 78 segments per shape,
# plus spillover from short shapes. Retain the 96-handle per-stream limit.
cpp.write_text(s.replace('max_capture_handles=128;', 'max_capture_handles=640;'))
py=cpp.with_suffix('.py')
assert not py.is_symlink()
s=py.read_text()
assert s.count('96, 128, 154)')==1
s=s.replace('96, 128, 154)', '96, 128, 154, 160, 231, 240, 308, 320, 385)')
compile(s,str(py),'exec')
py.write_text(s)
