"""Re-admit the faster 48-row plans on the unmodified zero-workspace library."""
import ctypes
import importlib.util
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import torch
from hcu_adapter.kernels import int8_scaled_mm_cpp as mm
from tune_gate48 import bench, check
from statistics import median

plans = {
    10816:'Cijk_Alik_Bljk_I8BS_MT96x64x256_TT6_2_WG16_32_1_MFWGS512_SLC_WGM8_bias_channelwise',
    4096:'Cijk_Alik_Bljk_I8BS_MT64x48x256_TT8_6_WG8_8_4_MFWGS256_WGM8_bias_channelwise',
}


def validate(alt, lib, n):
    check()
    rel = Path('gfx938_64') / f'48_{n}_6144.plan'
    dest = mm._library().plan_root / rel
    if dest.exists():
        print('retaining existing plan', dest)
        return
    plan = lib.plan_root / rel
    plan.parent.mkdir(parents=True, exist_ok=True)
    plan.write_text(plans[n]+'\n')
    a = torch.empty(48,6144,dtype=torch.int8,device='cuda')
    w = torch.randint(-127,128,(n,6144),dtype=torch.int8,device='cuda')
    sa = torch.empty(48,1,device='cuda')
    sw = torch.empty(n,1,device='cuda')
    funcs = [lambda: mm.try_scaled_mm(a,w,sa,sw), lambda: alt.try_scaled_mm(a,w,sa,sw)]
    times = [[],[]]
    for i in range(10):
        a.random_(-127,128)
        sa.uniform_(0,.01)
        sw.uniform_(0,.01)
        if i == 0:
            a[0].zero_()
            a[1].fill_(-127)
            if funcs[1]() is None:
                print(n, 'not supported')
                return
            name = ctypes.create_string_buffer(512)
            assert lib.hcu_int8_lt_name(0,48,n,6144,name,len(name)) == 1
            if name.value.decode() != plans[n]:
                print(n,'not selected',name.value)
                return
        results = {}
        for j in (i%2,1-i%2):
            us, (results[j],) = bench(funcs[j])
            if i >= 2:
                times[j].append(us)
        if not results[0].equal(results[1]):
            print(n, 'rejected', i)
            return
    ratio = median(times[1])/median(times[0])
    print(n, 'verified', times, ratio)
    if ratio < .97:
        check()
        assert not dest.exists()
        plan.replace(dest)
        print('installed',dest)


if __name__ == '__main__':
    check()
    torch.manual_seed(463)
    with TemporaryDirectory(dir=Path.cwd()) as d:
        path = Path(d)
        orig = mm._library()
        lib = ctypes.CDLL(shutil.copyfile(orig._name, path/'compare.so'))
        lib.hcu_int8_lt_run.argtypes = orig.hcu_int8_lt_run.argtypes
        lib.plan_root = path/'plans'
        spec = importlib.util.spec_from_file_location('test_lt', mm.__file__)
        alt = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(alt)
        def library():
            return lib
        from functools import lru_cache
        alt._library = lru_cache(maxsize=1)(library)
        alt._library()
        for n in plans:
            validate(alt, lib, n)
