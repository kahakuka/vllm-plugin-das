"""Read the 16 peer counters and local generation once after graph capture."""
from pathlib import Path
import sys
root=Path(sys.argv[1])
assert root.name in ('trace72','joined72','notify60','notify66')
def replace(rel,old,new):
    path=root/rel
    text=path.read_text()
    assert not path.is_symlink() and text.count(old)==1
    text=text.replace(old,new)
    compile(text,str(path),'exec')
    path.write_text(text)
replace('hcu_vllm_das/peer6.py','    def close(self):','''        PeerGroup.current = self

    def check_join(self):
        from vllm.logger import init_logger
        header=(C.c_uint*17)()
        copy=self.lib.hipMemcpy
        copy.argtypes=[P,P,C.c_size_t,I]
        checked(copy(header,self.peers[self.rank],C.sizeof(header),2))
        counters=[None]*16
        dist.all_gather_object(counters,list(header),self.group)
        if len({v for row in counters for v in row})!=1 or header[-1]%2:
            raise RuntimeError(f"EP16 capture generation mismatch {counters}")
        init_logger("vllm.hy4.ep").info_once(f"HY4 EP16 capture synchronized {header[-1]}")

    def close(self):''')
old='                cuda_graph_memory_bytes = self.model_runner.capture_model()'
replace('vllm/v1/worker/gpu_worker.py',old,old+'''

                if (self.use_v2_model_runner and self.vllm_config.parallel_config.enable_expert_parallel
                        and hasattr(PeerGroup, "current")):
                    torch.accelerator.synchronize()
                    get_ep_group().barrier()
                    PeerGroup.current.check_join()''')
