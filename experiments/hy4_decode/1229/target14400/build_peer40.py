from pathlib import Path

s=Path('peer39.hip').read_text().replace('local_factor=peak==0 ? 0.f : 127.f/peak;', '''// Match the Adapter minimum independently of EP16 transport.
        peak=fmaxf(peak,1.e-10f);
        local_factor=127.f/peak;''')
Path('peer40.hip').write_text(s)
for name in ('peer39.py','route39.py','check_peer39.py'):
    s=Path(name).read_text().replace('peer39','peer40').replace('route39','route40').replace('peer36/39','peer36/40')
    if name.startswith('check'):
        s=s[:s.index('                from lightop import op')]+'''                from lightop.quant import per_token_quant_int8
                q,s=quant
                rq,rs=per_token_quant_int8(x)
'''+s[s.index('                assert torch.equal(rq,q)'):]
    if name.startswith('route'):
        s=s[:s.index('            from lightop import op')]+s[s.index('            def shared_gate'):]
        s=s[:s.index('                    q=torch.empty_like(x')]+'''                    q,scale=per_token_quant_int8(x)
'''+s[s.index('                return try_scaled_mm(q,up'):]
    Path(name.replace('39','40')).write_text(s)
