from pathlib import Path
s=Path('bench_tp_comm.py').read_text()
s=s.replace("['default','LL','Simple','LL128']","['default',2,4,8,12,16,24,32]").replace("os.environ['NCCL_PROTO']=proto","os.environ.update(NCCL_MIN_NCHANNELS=str(proto),NCCL_MAX_NCHANNELS=str(proto))")
s=s.replace("HIP_VISIBLE_DEVICES='0,1'","HIP_VISIBLE_DEVICES='4,5'").replace("29345","29346")
Path('bench_ch.py').write_text(s)
