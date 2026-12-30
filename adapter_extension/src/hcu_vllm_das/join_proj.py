"""HY4 fixed checkpoint only: share the token quantizer and one projection."""
import torch

def project(layer,x,quant_pair=None):
    a=layer.fused_qkv_a_proj
    g=layer.linear_gate
    if (g is None or layer.use_hpc_gated_mla or x.dtype!=torch.bfloat16
        or not x.numel() or x.ndim!=2 or g.weight.shape!=(6144,8192)
        or a.weight.shape!=(6144,2624) or a.bias is not None or g.bias is not None
        or not all(getattr(m,'_hcu_lightop_int8_witness',None) for m in (a,g))):
        assert quant_pair is None
        return a(x)[0],None
    from lightop.quant import per_token_quant_int8
    first=not hasattr(layer,'_joined_qkv')
    if first:
        assert quant_pair is None
        assert not torch.cuda.is_current_stream_capturing()
        weights=torch.cat([a.weight.T,g.weight.T],0).T
        scales=torch.cat([a.weight_scale.reshape(-1,1),g.weight_scale.reshape(-1,1)])
        layer._joined_qkv=weights,scales
    weights,scales=layer._joined_qkv
    q,s=per_token_quant_int8(x.contiguous()) if quant_pair is None else quant_pair
    out=torch.ops.vllm.int8_scaled_mm_func(q,weights,s,scales,x.dtype,None)
    qkv,gate=out.split([2624,8192],-1)
    if first:
        assert torch.equal(qkv,a(x)[0]) and torch.equal(gate,g(x)[0])
        print('HY4 joined projections verified',flush=True)
    return qkv,gate
