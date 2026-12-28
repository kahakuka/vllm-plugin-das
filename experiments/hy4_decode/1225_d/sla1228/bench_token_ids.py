"""Time standalone P or D with exact input IDs from the Hy4 benchmark text."""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import aiohttp


DP_RANKS = 16
MODEL = "/model_copy/Hy4-Channel-INT4-w4a8"
PREFIX_LEN = 115984
SUFFIX_LEN = 6128
INPUT_LEN = PREFIX_LEN + SUFFIX_LEN


def payloads(dataset, count, output, offset):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    with dataset.open(encoding="utf-8") as stream:
        rows = [json.loads(line)["prompt"] for line in stream if line.strip()]
    sample = tokenizer.encode(rows[0], add_special_tokens=False)
    prefix = sample[:PREFIX_LEN]
    if len(prefix) != PREFIX_LEN or offset + count > len(rows):
        raise ValueError("The selected dataset does not have enough input tokens or rows")
    padding = sample[-SUFFIX_LEN:]
    prompts = []
    for text in rows[offset:offset + count]:
        ids = tokenizer.encode(text, add_special_tokens=False)
        suffix = (ids[PREFIX_LEN:] + padding)[:SUFFIX_LEN]
        prompts.append(prefix + suffix)
    bodies = {}
    for size in {1, output}:
        bodies[size] = [
            json.dumps(dict(model=MODEL, prompt=prompt, max_tokens=size,
                            temperature=0.9, seed=0, ignore_eos=True, stream=True,
                            stream_options={"include_usage": True}), separators=(",", ":")).encode()
            for prompt in prompts
        ]
    return bodies


async def issue(session, endpoint, body, index, pin, rank=None):
    start = perf_counter()
    first = last = None
    usage = None
    count = 0
    headers = {"Content-Type": "application/json"}
    if pin:
        rank = index % DP_RANKS if rank is None else rank
        headers["X-data-parallel-rank"] = str(rank)
    async with session.post(endpoint + "/v1/completions", data=body, headers=headers) as resp:
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {(await resp.text())[:500]}")
        async for event in resp.content:
            if not event.startswith(b"data: ") or event.strip() == b"data: [DONE]":
                continue
            now = perf_counter()
            reply = json.loads(event[6:])
            if reply.get("error"):
                raise RuntimeError(str(reply["error"]))
            choices = reply.get("choices") or []
            if choices and choices[0].get("text"):
                first = now if first is None else first
                last = now
                count += 1
            if reply.get("usage"):
                usage = reply["usage"]
    if first is None or usage is None:
        raise RuntimeError(f"No text or token usage for request {index}: {usage}")
    return dict(index=index, rank=rank,
                ttft_ms=1000 * (first - start), generation_ms=1000 * (last - first),
                stream_chunks=count, **usage)


async def phase(session, args, bodies, concurrency, output, name):
    print(f"{name}: starting {len(bodies)} prompts, concurrency {concurrency}", flush=True)
    async with session.get(args.endpoint + "/metrics") as resp:
        resp.raise_for_status()
        (args.out / f"{name}_before.prom").write_text(await resp.text())
    gate = asyncio.Semaphore(concurrency)

    slots = None
    if getattr(args, "fixed_slots", False):
        slots = asyncio.Queue()
        for i in range(concurrency):
            slots.put_nowait(i % DP_RANKS)

    async def request(index, body):
        async with gate:
            rank = slots.get_nowait() if slots is not None else None
            try:
                result = await issue(session, args.endpoint, body, index + args.offset, args.pin_dp, rank)
                print(f"{name}: request {index + 1}/{len(bodies)}, TTFT {result['ttft_ms']:.1f} ms", flush=True)
                return result
            except Exception as error:
                return dict(index=index, error=str(error))
            finally:
                if slots is not None:
                    slots.put_nowait(rank)

    start = perf_counter()
    rows = await asyncio.gather(*(request(i, b) for i, b in enumerate(bodies)))
    elapsed = perf_counter() - start
    async with session.get(args.endpoint + "/metrics") as resp:
        resp.raise_for_status()
        (args.out / f"{name}_after.prom").write_text(await resp.text())
    good = [r for r in rows if r.get("prompt_tokens") == INPUT_LEN and r.get("completion_tokens") == output]
    s = dict(phase=name, completed=len(good), failed=len(rows) - len(good), duration_s=elapsed,
             concurrency=concurrency, prompt_tokens=INPUT_LEN, output_tokens=output, dp_affinity=args.pin_dp,
             rps=len(good) / elapsed, total_tps=len(good) * (INPUT_LEN + output) / elapsed,
             mean_ttft_ms=mean(r["ttft_ms"] for r in good) if good else None,
             mean_tpot_ms=mean(r["generation_ms"] / (output - 1) for r in good) if good and output > 1 else None,
             rows=rows)
    (args.out / f"{name}.json").write_text(json.dumps(s, indent=2))
    print(json.dumps({k: v for k, v in s.items() if k != "rows"}), flush=True)
    if s["failed"]:
        raise RuntimeError(f"{name} contains failed requests or incorrect token counts")


async def run(args, bodies):
    timeout = aiohttp.ClientTimeout(total=1800, sock_read=1500)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        if args.replay:
            await phase(session, args, bodies[1], args.fill_concurrency, 1, "fill")
        elif args.output == 1:
            await phase(session, args, bodies[1][:1], 1, 1, "warmup")
        await phase(session, args, bodies[args.output], args.concurrency, args.output, "bench")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--count", type=int, required=True)
    ap.add_argument("--concurrency", type=int, required=True)
    ap.add_argument("--output", type=int, choices=[1, 1078], required=True)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--pin-dp", action="store_true")
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--fill-concurrency", type=int, default=4)
    args = ap.parse_args()
    args.out.mkdir(parents=False, exist_ok=False)
    bodies = payloads(args.dataset, args.count, args.output, args.offset)
    fingerprints = [hashlib.sha256(p).hexdigest() for p in bodies[args.output]]
    (args.out / "requests.json").write_text(json.dumps(fingerprints, indent=2))
    asyncio.run(run(args, bodies))


if __name__ == "__main__":
    main()
