from pathlib import Path
src=Path('tp2rs/hcu_vllm_das/moe')
raw=(src/'hy4_native_activation.py').read_text()
core=raw[raw.index('@triton.jit'):raw.index('def quantize(')]
vals=(src/'clamped_int8_triton.py').read_text().split('@triton.jit\ndef _clamped_int8_2304')[0].split('from vllm.triton_utils import tl, triton')[1]
kernel=core.replace('def _quantize','def _compact')
kernel=kernel[:kernel.index('    expert =')]+'''    local = tl.program_id(0)
    ids = tl.arange(0, 16)
    counts = tl.load(COUNTS + ids * COUNT_STRIDE)
    ends = tl.sum(tl.where(ids[None,:] <= ids[:,None], counts[None,:], 0), 1)
    end = tl.sum(counts, 0)
    cols = tl.arange(0, 2048)
    while local < end:
        done = ends <= local
        expert = tl.sum(done.to(tl.int32), 0)
        row = local - tl.sum(tl.where(done, counts, 0), 0)
'''+kernel[kernel.index('        offset ='):]
kernel=kernel.replace('row += PARALLEL','local += PARALLEL')
Path('act_kernel.py').write_text('import triton, triton.language as tl\n'+vals+core+kernel)
