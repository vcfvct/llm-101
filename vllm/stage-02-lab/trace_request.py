"""Trace one streaming request by its explicit external request ID."""

import asyncio
import time
import uuid

from openai import AsyncOpenAI

MODEL = "Qwen/Qwen3.5-0.8B"


async def main() -> None:
    client = AsyncOpenAI(base_url="http://localhost:8000/v1", api_key="unused")
    external_id = f"stage2-{uuid.uuid4().hex[:12]}"
    start = time.perf_counter()
    chunks = 0
    response_id = None

    print(f"external_id={external_id}")
    stream = await client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": "Explain why a paged KV cache helps LLM serving.",
            }
        ],
        max_tokens=48,
        temperature=0.7,
        stream=True,
        stream_options={"include_usage": True},
        extra_headers={"X-Request-Id": external_id},
        extra_body={"request_id": external_id, "return_token_ids": True},
    )

    async for chunk in stream:
        now = time.perf_counter()
        if response_id is None:
            response_id = chunk.id
            prompt_token_ids = getattr(chunk, "prompt_token_ids", None)
            print(f"response_id={response_id}")
            print(f"prompt_token_count={len(prompt_token_ids or [])}")
            if prompt_token_ids:
                print(f"prompt_token_ids={prompt_token_ids}")

        delta = chunk.choices[0].delta.content if chunk.choices else None
        token_ids = (
            getattr(chunk.choices[0], "token_ids", None) if chunk.choices else None
        )
        finish_reason = chunk.choices[0].finish_reason if chunk.choices else None
        if delta or token_ids:
            chunks += 1
            print(
                f"+{(now - start) * 1000:8.1f}ms  "
                f"token_ids={token_ids}  text={delta!r}"
            )
        if finish_reason:
            print(
                f"finished={finish_reason}  chunks={chunks}  "
                f"elapsed={(now - start) * 1000:.1f}ms"
            )
        usage = getattr(chunk, "usage", None)
        if usage:
            print(
                f"usage: prompt={usage.prompt_tokens}  "
                f"completion={usage.completion_tokens}  "
                f"total={usage.total_tokens}"
            )


asyncio.run(main())
