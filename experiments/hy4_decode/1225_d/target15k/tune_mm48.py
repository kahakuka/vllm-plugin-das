"""Offline only. Compare stock LT with a private single-device 32 MiB workspace."""
from importlib import util
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import torch
from hcu_adapter.kernels import int8_scaled_mm_cpp as mm
from tune_gate48 import bench, check, gate, per_token_quant_int8, quant, rand


def compare(a, b):
    times = [[], []]
    for i in range(8):
        outputs = {}
        for j in (i % 2, 1 - i % 2):
            us, outputs[j] = bench((a, b)[j])
            if i >= 2:
                times[j].append(us)
        assert len(outputs[0]) == len(outputs[1])
        assert all(x.equal(y) for x, y in zip(outputs[0], outputs[1]))
    x, y = map(median, times)
    print('paired', times, 'ratio', round(y / x, 4), flush=True)


def offline_module(root):
    src = Path(mm.__file__)
    cpp = src.with_suffix('.cpp').read_text()
    py = src.read_text()
    for old, new in [
        ('namespace {', 'namespace {\nthread_local void* scratch;'),
        ('size_t workspace=0;', 'size_t workspace=32<<20;'),
        ('&selected,nullptr,0,stream', '&selected,scratch,32<<20,stream'),
        (' || choices[0].workspaceSize)', ' || choices[0].workspaceSize>(32<<20))'),
        ('!candidate.workspaceSize &&', 'candidate.workspaceSize<=(32<<20) &&'),
        (' || candidate.workspaceSize)', ' || candidate.workspaceSize>(32<<20))'),
        (' ||\n                   (name.find("_GSU")!=std::string::npos && name.find("_GSU1_SU0_")==std::string::npos)', ''),
        ('int allow_tune) {', 'int allow_tune,void* workspace) {\n    scratch=workspace;')
    ]:
        assert cpp.count(old) == 1, old
        cpp = cpp.replace(old, new)
    py = py.replace('ctypes.c_char_p,ctypes.c_int]', 'ctypes.c_char_p,ctypes.c_int,ctypes.c_void_p]')
    py = py.replace('directory,allow_tune)', 'directory,allow_tune,workspace.data_ptr())')
    file = root / src.name
    file.with_suffix('.cpp').write_text(cpp)
    file.write_text(py)
    spec = util.spec_from_file_location('offline_lt', file)
    mod = util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.workspace = torch.empty(32<<20, dtype=torch.uint8, device='cuda')
    mod._library().plan_root = root / 'plans'
    return mod


def run(mod, m, n, k):
    check()
    print('shape', m, n, k)
    a = torch.randint(-127, 128, (m, k), device='cuda', dtype=torch.int8)
    w = torch.randint(-127, 128, (n, k), device='cuda', dtype=torch.int8)
    sa = torch.rand(m, 1, device='cuda') / 100
    sw = torch.rand(n, 1, device='cuda') / 100
    args = (a, w, sa, sw)
    assert mod.try_scaled_mm(*args, tune=True) is not None
    base = lambda: mm.try_scaled_mm(*args)
    test = lambda: mod.try_scaled_mm(*args)
    plan = mod._library().plan_root / 'gfx938_64' / f'{m}_{n}_{k}.plan'
    print('solution', plan.read_text().strip()[:180])
    for i in range(6):
        a.random_(-127, 128)
        sa.uniform_(0, .01)
        sw.uniform_(0, .01)
        if not base().equal(test()):
            print('mismatch', i)
            return
    compare(base, test)


if __name__ == '__main__':
    check()
    torch.manual_seed(20261229)
    for stride in (10816, 8192):
        x = rand(48, 8192)
        g = rand(48, stride)[:, -8192:]
        print('gate', stride)
        compare(lambda: per_token_quant_int8(gate(x, g)), lambda: quant(x, g, 8))
    with TemporaryDirectory(dir=Path.cwd()) as d:
        mod = offline_module(Path(d))
        for m in [48, 24]:
            for n, k in [(10816,6144), (6144,8192), (8192,2048), (6144,2048), (4096,6144)]:
                run(mod, m, n, k)
