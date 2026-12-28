from collections import Counter

def counts(file):
    result=Counter()
    for row in file.read_text().splitlines():
        if row.startswith('vllm:'):
            metric, _, rest = row.partition('{')
            if rest:
                result[metric[5:]] += float(rest.rsplit('}',1)[1].split()[0])
    return result

def deltas(dest):
    d=counts(dest/'bench_after.prom')
    d.subtract(counts(dest/'bench_before.prom'))
    drafts=d['spec_decode_num_drafts_total']
    tokens=d['spec_decode_num_draft_tokens_total']
    accept=d['spec_decode_num_accepted_tokens_total']
    length=1+accept/drafts if drafts else 0
    count=d['request_time_per_output_token_seconds_count']
    return dict(accept_length=length, acceptance=accept/tokens if tokens else None,
                k_effective=tokens/drafts if drafts else None,
                preemptions=d['num_preemptions_total'], server_requests=count,
                server_tpot_ms=1000*d['request_time_per_output_token_seconds_sum']/count if count else None,
                verified=abs(length-4)<0.05 and d['num_preemptions_total']==0)
