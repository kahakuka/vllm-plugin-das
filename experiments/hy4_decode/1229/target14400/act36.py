import ctypes as c
from pathlib import Path
import torch

P=c.c_void_p
lib=c.CDLL(str(Path(__file__).resolve().parents[2 if __package__ else 0]/"libact36.so"))
lib.launch.argtypes=[P,P,P,c.c_int,P]

def run(x,mode):
    assert x.is_cuda and x.dtype==torch.bfloat16 and x.shape==(36,4096) and x.is_contiguous()
    q=x.new_empty((36,2048),dtype=torch.int8)
    s=x.new_empty((36,1),dtype=torch.float32)
    status=lib.launch(x.data_ptr(),q.data_ptr(),s.data_ptr(),mode,torch.cuda.current_stream(x.device).cuda_stream)
    if status: raise RuntimeError(f'act36 HIP failure {status}')
    return q,s
