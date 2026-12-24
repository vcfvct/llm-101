"""Measure streaming requests and sample scheduler metrics from a vLLM server."""

import argparse
import asyncio
import json
import math
import time
import uuid

import httpx
from openai import AsyncOpenAI

MODEL = "Qwen/Qwen3.5-0.8B"
GAUGES = {
    "running": "vllm:num_requests_running",
    "waiting": "vllm:num_requests_waiting",
    "kv": "vllm:kv_cache_usage_perc",
}
HISTOGRAMS = {
    "queue": "vllm:request_queue_time_seconds",
    "ttft": "vllm:time_to_first_token_seconds",
    "itl": "vllm:inter_token_latency_seconds",
}
PREEMPTIONS = "vllm:num_preemptions_total"


def parse_metrics(text: str, names: set[str], engine: str) -> dict[str, float]:
    values = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        metric, _, value = line.partition(" ")
        name, _, rest = metric.partition("{")
        if name not in names:
            continue
        labels = rest.removesuffix("}").split(",")
        if f'engine="{engine}"' not in labels:
            continue
        if name in values:
            raise ValueError(f"multiple samples for {name} on engine {engine}")
        values[name] = float(value)
    missing = names - values.keys()
    if missing:
        raise ValueError(f"missing metrics for engine {engine}: {sorted(missing)}")
    return values


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    lower = math.floor(index)
    upper = math.ceil(index)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def summarize(values: list[float]) -> dict[str, float | int | None]:
    return {
        "n": len(values),
        "mean": sum(values) / len(values) if values else None,
        "p50": percentile(values, 0.50),
        "p95": percentile(values, 0.95),
        "p99": percentile(values, 0.99),
    }


def make_prompt(repeats: int, run_id: str, index: int) -> str:
    if repeats == 0:
        return f"Probe {run_id}-{index}: Explain why scheduling matters in one sentence."
    return (
        f"Probe {run_id}-{index}. "
        + "A database index is a data structure that speeds up reads. " * repeats
        + "Summarize this description in one sentence."
    )


async def get_metrics(
    client: httpx.AsyncClient, base_url: str, engine: str
) -> dict[str, float]:
    response = await client.get(f"{base_url}/metrics")
    response.raise_for_status()
    names = set(GAUGES.values()) | {PREEMPTIONS}
    for name in HISTOGRAMS.values():
        names.update((f"{name}_sum", f"{name}_count"))
    return parse_metrics(response.text, names, engine)


async def run_request(
    client: AsyncOpenAI, model: str, prompt: str, max_tokens: int, index: int
) -> dict:
    start = time.perf_counter()
    stamps = []
    usage = None
    finish = None
    stream = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=0,
        stream=True,
        stream_options={"include_usage": True},
        extra_body={"return_token_ids": True},
    )
    async for chunk in stream:
        if chunk.choices:
            choice = chunk.choices[0]
            token_ids = getattr(choice, "token_ids", None)
            if choice.delta.content or token_ids:
                stamps.append(time.perf_counter())
            if choice.finish_reason:
                finish = choice.finish_reason
        if chunk.usage:
            usage = chunk.usage
    if not stamps or usage is None or finish is None:
        raise RuntimeError(f"request {index}: missing token, usage, or finish event")
    return {
        "index": index,
        "ttft": stamps[0] - start,
        "itl": [b - a for a, b in zip(stamps, stamps[1:])],
        "elapsed": time.perf_counter() - start,
        "prompt_tokens": usage.prompt_tokens,
        "output_tokens": usage.completion_tokens,
        "finish": finish,
    }


async def main(args: argparse.Namespace) -> None:
    base_url = args.base_url.rstrip("/")
    run_id = uuid.uuid4().hex[:12]
    async with (
        httpx.AsyncClient(timeout=10) as metrics_client,
        AsyncOpenAI(base_url=f"{base_url}/v1", api_key="unused") as client,
    ):
        before = await get_metrics(metrics_client, base_url, args.engine)
        peaks = {key: 0.0 for key in GAUGES}
        done = asyncio.Event()

        async def poll() -> None:
            while not done.is_set():
                snapshot = await get_metrics(metrics_client, base_url, args.engine)
                for key, name in GAUGES.items():
                    peaks[key] = max(peaks[key], snapshot[name])
                try:
                    await asyncio.wait_for(done.wait(), timeout=args.poll_interval)
                except TimeoutError:
                    pass

        async def get_final_metrics() -> dict[str, float]:
            deadline = time.monotonic() + args.metric_wait
            snapshot = before
            while True:
                snapshot = await get_metrics(metrics_client, base_url, args.engine)
                for key, name in GAUGES.items():
                    peaks[key] = max(peaks[key], snapshot[name])
                count = HISTOGRAMS["queue"] + "_count"
                if snapshot[count] - before[count] >= args.requests:
                    return snapshot
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"metrics for {args.requests} requests did not arrive "
                        f"in {args.metric_wait}s (got {snapshot[count] - before[count]})"
                    )
                await asyncio.sleep(args.poll_interval)

        async def execute() -> list[dict]:
            semaphore = asyncio.Semaphore(args.concurrency)

            async def limited(index: int) -> dict:
                async with semaphore:
                    return await run_request(
                        client,
                        args.model,
                        make_prompt(args.prompt_repeats, run_id, index),
                        args.max_tokens,
                        index,
                    )

            tasks = [asyncio.create_task(limited(i)) for i in range(args.requests)]
            try:
                return await asyncio.gather(*tasks)
            finally:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

        poller = asyncio.create_task(poll())
        try:
            requests = await execute()
        finally:
            done.set()
            await poller
        after = await get_final_metrics()

    deltas = {}
    for key, name in HISTOGRAMS.items():
        count = after[f"{name}_count"] - before[f"{name}_count"]
        total = after[f"{name}_sum"] - before[f"{name}_sum"]
        deltas[key] = {
            "count": count,
            "sum_s": total,
            "mean_s": total / count if count else None,
        }

    print(json.dumps({
        "run_id": run_id,
        "config": vars(args),
        "client_seconds": {
            "ttft": summarize([r["ttft"] for r in requests]),
            "itl": summarize([gap for r in requests for gap in r["itl"]]),
            "elapsed": summarize([r["elapsed"] for r in requests]),
        },
        "tokens": {
            "prompt": [r["prompt_tokens"] for r in requests],
            "output": [r["output_tokens"] for r in requests],
        },
        "finish": [r["finish"] for r in requests],
        "server": deltas,
        "sampled_peaks": peaks,
        "preemptions": after[PREEMPTIONS] - before[PREEMPTIONS],
    }, indent=2))


def positive(value: str) -> int:
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return result


def nonnegative(value: str) -> int:
    result = int(value)
    if result < 0:
        raise argparse.ArgumentTypeError("must be at least 0")
    return result


def positive_float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise argparse.ArgumentTypeError("must be finite and greater than 0")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--engine", default="0")
    parser.add_argument("--concurrency", type=positive, default=1)
    parser.add_argument("--requests", type=positive, default=1)
    parser.add_argument("--prompt-repeats", type=nonnegative, default=0)
    parser.add_argument("--max-tokens", type=positive, default=32)
    parser.add_argument("--poll-interval", type=positive_float, default=0.05)
    parser.add_argument("--metric-wait", type=positive_float, default=15)
    args = parser.parse_args()
    if args.requests < args.concurrency:
        parser.error("--requests must be at least --concurrency")
    asyncio.run(main(args))
