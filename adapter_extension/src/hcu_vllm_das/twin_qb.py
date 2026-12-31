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
        return a(q_in)[0],q_in
    capturing=torch.cuda.is_current_stream_capturing()
    if not hasattr(layer,'_joined_qb'):
        if capturing:
            return a(q_in)[0],q_in
        weights=torch.cat((a.weight.T,b.weight.T),0).T
        scales=torch.cat((a.weight_scale.view(-1,1),b.weight_scale.view(-1,1)))
        layer._joined_qb=weights,scales
        layer._qb_checked=set()
    if capturing and rows not in layer._qb_checked:
        return a(q_in)[0],q_in
    weights,scales=layer._joined_qb
    out=torch.ops.vllm.int8_scaled_mm_func(q_in.data,weights,q_in.scale,scales,q_c.dtype,None)
    target,index=out.split((8192,4096),dim=-1)
    if rows not in layer._qb_checked:
        if not (target.equal(a(q_in)[0]) and index.equal(b(q_c)[0])):
            raise RuntimeError('HY4 joined Q projection mismatch')
        layer._qb_checked.add(rows)
        init_logger('vllm.hy4.joint').info_once(f'HY4 joint Q views verified {rows}')
    return target,index


def local_query(layer, q_in):
    """Replicate Q-B once and project only this rank's token rows."""
    from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm
    from vllm.distributed import get_tp_group
    from vllm.logger import init_logger
    from .tp_heads import local_indices
    tp = get_tp_group()
    rank = tp.rank_in_group
    m = q_in.data.shape[0] // 2
    a = layer.q_b_proj
    attn = layer.mla_attn
    capturing = torch.cuda.is_current_stream_capturing()
    if tp.world_size != 2 or a.weight.shape != (2048, 8192):
        return None
    if capturing:
        if (m not in getattr(layer, "_row_qb_verified", ())
                or 2*m not in getattr(attn, "_compact_verified", ())
                or not getattr(attn, "_early_verified", False)
                or not local_indices(2*m) or not getattr(tp._hy4_heads, "checked_early", False)):
            return None
    elif not hasattr(layer, "_row_qb"):
        w = tp.all_gather(a.weight.T.contiguous(), dim=0)
        s = tp.all_gather(a.weight_scale.reshape(-1, 1).contiguous(), dim=0)
        layer._row_qb = w, s
        layer._row_qb_verified = set()
    elif m in layer._row_qb_verified:
        return None
    sl = slice(rank*m, (rank+1)*m)
    w, s = layer._row_qb
    q = try_scaled_mm(q_in.data[sl], w, q_in.scale[sl], s)
    if capturing:
        if q is None:
            raise RuntimeError("HY4 missing local Q-B capture plan")
        init_logger("vllm.hy4.tp").info_once(f"HY4 local Q-B graph {m}")
        return q.view(2*m, 8192)
    else:
        ref = tp.all_gather(a(q_in)[0], dim=0).view(2, 2*m, 8192)
        if q is None or not q.equal(torch.cat((ref[0, sl], ref[1, sl]), 1)):
            raise RuntimeError(f"HY4 local Q-B mismatch {m}")
        layer._row_qb_verified.add(m)
    return None
