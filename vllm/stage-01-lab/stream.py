"""Stream two prompts with a shared prefix concurrently and time the tokens."""

import asyncio
import time

from openai import AsyncOpenAI

client = AsyncOpenAI(base_url="http://localhost:8000/v1", api_key="unused")

SHARED_PREFIX = "A database index is a data structure that speeds up reads. " * 60
PROMPTS = {
    "index": SHARED_PREFIX + "Summarize this description in one sentence.",
    "trade": SHARED_PREFIX + "What is its main storage tradeoff? Answer briefly.",
}


async def run(name: str, prompt: str) -> None:
    start = time.perf_counter()
    stamps = []
    stream = await client.responses.create(
        model="Qwen/Qwen3.5-0.8B",
        input=prompt,
        max_output_tokens=64,
        temperature=0.7,
        stream=True,
    )
    async for event in stream:
        if event.type == "response.output_text.delta":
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
