"""Use the verified BF16 projection only for the faster M60 Q-B path."""
from pathlib import Path
import shutil
import sys

src,name=sys.argv[1:]
root=Path(name)
assert root.name==name and not root.exists()
assert src in ('high66','peer60','dual60','ahead60','earlyjoin60')
lines=Path('logs/retry_proj_12288_2048.log').read_text().splitlines()
record,=(x for x in lines if x.startswith('verified 60 12288 2048 (64, 64, 64, 4, 2, 16, 2) '))
assert max(map(float,record.split()[-2:]))<.95 and 'complete 12288 2048' in lines
shutil.copytree(src,root,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
path=root/'hcu_adapter/kernels/int8_scaled_mm_cpp.py'
assert not path.is_symlink()
shutil.copy2('proj_tile.py',path.with_name('proj_tile.py'))
text=path.read_text()
line='        # Capture must never compile a library or create a plan directory.'
assert text.count(line)==1
text=text.replace(line,'''        if not tune and (m,n,k)==(60,12288,2048):
            from .proj_tile import run
            result=run(a,w,sa,sw,64,64,64,4,2,16,2)
            if not capturing and not getattr(try_scaled_mm,'_proj60_verified',False):
                from vllm.logger import init_logger
                reference=torch.empty_like(result)
                lib=_library()
                if lib is None:
                    raise RuntimeError('Missing projection reference')
                code=lib.hcu_int8_lt_run(m,n,k,a.data_ptr(),w.data_ptr(),sa.data_ptr(),sw.data_ptr(),
                    reference.data_ptr(),torch.cuda.current_stream(a.device).cuda_stream,
                    _plan_directory(lib.plan_root,a.device),1)
                if code<=0 or not result.equal(reference):
                    raise RuntimeError('HY4 projection mismatch')
                try_scaled_mm._proj60_verified=True
                init_logger('vllm.hy4.proj').info_once('HY4 Q-B 60 projection verified')
            return result
'''+line)
compile(text,str(path),'exec')
path.write_text(text)
