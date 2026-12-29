"""Search around 64 first. Move up only when the prior tier meets the latency cutoff."""
def should_run(c, tried):
    prior = [r for r in tried if r['waves']==3]
    if not prior:
        return True
    passed = [r['concurrency'] for r in prior if r['latency_ok']]
    if passed:
        return c > max(passed) and all(r['latency_ok'] for r in prior)
    return c < min(r['concurrency'] for r in prior)
