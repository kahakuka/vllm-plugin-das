"""Store a rounded FP32 copy for the router in the BF16 iHC epilogue."""
from pathlib import Path
s=Path('ihc_prefetch.py').read_text()
s=s.replace('    output_ptr,\n    post_ptr,','    output_ptr,\n    router_ptr,\n    post_ptr,')
s=s.replace('        output,\n        post,','        output,\n        router,\n        post,')
s=s.replace('    post = torch.empty(', '    router = torch.empty_like(output, dtype=torch.float32)\n    post = torch.empty(')
s=s.replace('    return output, post, y','    return output, post, y, router')
start=s.index('        tl.store(\n            output_ptr')
end=s.index('\n\n',start)
s=s[:start]+'''        rounded = (output * reciprocal_rms * norm_weight).to(output_ptr.dtype.element_ty)
        index = token_idx * HIDDEN_SIZE + offsets
        tl.store(output_ptr + index, rounded, mask=hidden_mask)
        tl.store(router_ptr + index, rounded.to(tl.float32), mask=hidden_mask)'''+s[end:]
s=s.replace('    if num_tokens == 0:'+s.split('    if num_tokens == 0:')[1].split('    output = torch.empty(')[0], '    assert num_tokens == 36\n')
assert s.count('router_ptr')==2
compile(s,'cast36.py','exec')
Path('cast36.py').write_text(s)
