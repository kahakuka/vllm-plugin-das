"""Share INT8 quantization and GEMM between a local Q projection and replicated index Q."""
import torch

def joined(layer, q_in, q_c):
    from vllm.model_executor.layers.fusion.quant_activation import get_input_quant_key
    from vllm.model_executor.layers.quantization.utils.quant_utils import kInt8DynamicTokenSym
    from vllm.logger import init_logger
    a,b=layer.q_b_proj,layer.indexer.wq_b
    rows=q_c.shape[0]
    if not (getattr(b,'_hcu_lightop_int8_witness',None)
            and get_input_quant_key(b)==kInt8DynamicTokenSym
            and a.weight.shape==(2048,8192) and b.weight.shape==(2048,4096)
            and a.weight.dtype==b.weight.dtype==torch.int8 and a.bias is b.bias is None):
        return a(q_in)[0],q_c
    capturing=torch.cuda.is_current_stream_capturing()
    if not hasattr(layer,'_joined_qb'):
        if capturing:
            return a(q_in)[0],q_c
        weights=torch.cat((a.weight.T,b.weight.T),0).T
        scales=torch.cat((a.weight_scale.view(-1,1),b.weight_scale.view(-1,1)))
        layer._joined_qb=weights,scales
        layer._qb_checked=set()
    if capturing and rows not in layer._qb_checked:
        return a(q_in)[0],q_c
    weights,scales=layer._joined_qb
    out=torch.ops.vllm.int8_scaled_mm_func(q_in.data,weights,q_in.scale,scales,q_c.dtype,None)
    target,index=out.split((8192,4096),dim=-1)
    target,index=target.contiguous(),index.contiguous()
    if rows not in layer._qb_checked:
        if not (target.equal(a(q_in)[0]) and index.equal(b(q_c)[0])):
            raise RuntimeError('HY4 joined Q projection mismatch')
        layer._qb_checked.add(rows)
        init_logger('vllm.hy4.joint').info_once(f'HY4 joint Q verified {rows}')
    return target,(q_c,index)
