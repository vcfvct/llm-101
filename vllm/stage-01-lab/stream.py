"""Stream a short and a long prompt concurrently and time the tokens."""

import asyncio
import time

from openai import AsyncOpenAI

client = AsyncOpenAI(base_url="http://localhost:8000/v1", api_key="unused")

PROMPTS = {
    "short": "The capital of France is",
    "long": "A database index is a data structure that speeds up reads. " * 60,
}


async def run(name: str, prompt: str) -> None:
    start = time.perf_counter()
    stamps = []
    stream = await client.completions.create(
        model="facebook/opt-125m",
        prompt=prompt,
        max_tokens=64,
        temperature=0,
        stream=True,
        extra_body={"ignore_eos": True},
    )
    async for chunk in stream:
        if chunk.choices:
            stamps.append(time.perf_counter())
    ttft = stamps[0] - start
    itl = (stamps[-1] - stamps[0]) / (len(stamps) - 1)
    print(
        f"{name:5}  chunks={len(stamps)}  TTFT={ttft * 1000:.0f}ms  "
        f"mean ITL={itl * 1000:.1f}ms  total={stamps[-1] - start:.2f}s"
    )


async def main() -> None:
    await asyncio.gather(*(run(name, prompt) for name, prompt in PROMPTS.items()))


asyncio.run(main())
