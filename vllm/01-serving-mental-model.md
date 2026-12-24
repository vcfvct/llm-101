# Stage 1: Serving mental model

Reading: `docs/design/arch_overview.md`, `docs/usage/v1_guide.md`,
`docs/getting_started/quickstart.md`

## Why vLLM exists

Training processes large fixed batches with a known shape. Serving gets requests
that arrive at any time, with different prompt and output lengths, and each one
generates a token at a time while holding GPU memory (the KV cache). The problem
is keeping the GPU busy without running out of that memory.

## Terms

| Term | Meaning | Database / systems analogy |
| --- | --- | --- |
| Prefill | Process prompt tokens and fill the KV cache; compute-heavy | Loading the working set |
| Decode | Generate one token per step (more with speculative decoding); usually memory-bandwidth-heavy | Many small incremental reads |
| TTFT | Time to first token: queueing + prefill | Time to first row |
| ITL | Gap between consecutive streamed tokens | Gap between result batches |
| TPOT | Average time per output token after the first, per request | Per-row fetch time |
| Continuous batching | Requests join and leave the batch at every step | Scheduling per operator, not per query |
| KV cache | Stored attention keys and values for processed tokens | Buffer pool |
| Block allocation | KV memory is handed out in fixed-size blocks | Page allocation |
| Preemption / recompute | Out of blocks: evict a running request, recompute it later | Abort and replay |
| TP (tensor parallel) | Split each layer's weights across GPUs | Partitioning one operation |
| PP (pipeline parallel) | Split layers into stages across GPUs | Pipeline stages |
| DP (data parallel) | Independent engine replicas | Read replicas, each with its own cache |
| Admission control | Reject work beyond a queue limit | Connection limit |

The scheduler has no separate prefill and decode phases. Each step it spends a
token budget (`max_num_batched_tokens`) on whatever each request still needs.

## Lab

Run from `stage-01-lab/` with the GPU environment described in
[`README.md`](README.md).

**Offline chat:**

```bash
~/.venvs/vllm-study-gpu/bin/python offline.py
```

**Server** (terminal 1):

```bash
~/.venvs/vllm-study-gpu/bin/vllm serve Qwen/Qwen3.5-0.8B \
  --language-model-only --dtype float16 --max-model-len 1024 \
  --max-num-seqs 16 --gpu-memory-utilization 0.90 --host 127.0.0.1
```

Qwen3.5 is a hybrid model, so its per-sequence Mamba state consumes cache
memory. The sequence cap keeps the lab within the T500's 4 GB VRAM.

**Client** (terminal 2), using the OpenAI Responses API:

```bash
~/.venvs/vllm-study-gpu/bin/python stream.py
curl -s localhost:8000/metrics | grep -E '^vllm:(num_requests|kv_cache|prefix_cache|prompt_tokens_total|generation_tokens_total)'
ps -eo pid,ppid,rss,cmd | grep -iE 'vllm' | grep -v grep
```

### Reference results (Ubuntu, NVIDIA T500 4 GB, 2026-12-24)

The Qwen3.5 offline `LLM.chat()` lab and Responses API server both completed.
Concurrent streaming produced:

| Prompt | TTFT | Mean ITL |
| --- | --- | --- |
| short | 592 ms | 115.2 ms |
| long | 1,262 ms | 285.3 ms |

- Qwen3.5 uses its hybrid stack: 18 Gated DeltaNet layers and 6 Triton
  attention layers. The T500's compute capability 7.5 does not support
  FlashAttention 2.
- The warning that FlashInfer kernels are disabled is harmless for this lab;
  vLLM fell back to supported kernels.
- The 4 GB T500 needs `--max-num-seqs 16`; the default 256 exceeds the
  Mamba-state cache available to this hybrid model.
- EngineCore used about 2,704 MiB of GPU memory.
- These are one-pass numbers from a small sample; do not use them for sizing.

### My observations

- vLLM's scheduler spends a token budget on active requests; it does not enforce
  separate scheduler-wide prefill and decode phases.
- `kv_cache_usage_perc` measures blocks currently owned by running requests.
  When a request finishes, vLLM releases its block references and usage can
  return to 0%, even though GPU memory remains allocated to the engine.
- Prefix-cached blocks return to the free-block/LRU pool. They remain available
  for reuse but are eviction candidates and do not count as actively used.
- Prefix-cache hits require complete hashed blocks. Qwen3.5's aligned block
  size is 576 tokens in this run, so a repeated 721-token prefix can reuse a
  complete 576-token block while the remaining partial block is not reusable.
- Physical GPU memory, logical KV occupancy, and prefix-cache hit rate are
  different signals: preallocation changes slowly, active ownership reflects
  running requests, and the hit rate reflects cumulative block reuse.
- TP cooperates as one model instance: use it when the model does not fit on
  one GPU or lower latency requires distributing one request's work. DP runs
  independent replicas: prefer it for throughput when the model already fits
  on one GPU. One request too large or slow suggests TP; many requests suggest
  DP.
- TP workers share scheduler state but shard weights and KV capacity. DP
  engines have separate schedulers, full model copies, and KV caches; a
  prefix cached on one DP engine is not a hit on another.

## Stage 1 completion

The environment, offline `LLM.chat()` path, Responses API server, concurrent
streaming, metrics, TP/DP ownership, and prefix-cache behavior were verified on
the NVIDIA T500. The stage is complete; Stage 2 will trace one request across
the API server, input processor, EngineCore, scheduler, and output processor.

## Milestone: process diagrams

Draw these yourself before reading the answer. For each, mark who owns requests,
scheduler state, weights, and KV memory.

1. One GPU
2. `TP=2`
3. `DP=2`

### My diagrams

-

<br><br><br><br><br><br><br><br><br><br><br><br>

## Answer

**One GPU:** 2 processes. The worker runs inside EngineCore (`uni` executor).

```text
API server  --ZMQ-->  EngineCore [ scheduler | worker + GPU ]
```

**TP=2:** 4 processes.

```text
API server --> EngineCore [scheduler] --+--> Worker 0 (GPU 0)
                                        +--> Worker 1 (GPU 1)
```

**DP=2** (internal load balancing): 7 processes, 2 API servers by default.

```text
API server 0 --+--> EngineCore 0 [scheduler] --> Worker 0 (GPU 0)
API server 1 --+--> EngineCore 1 [scheduler] --> Worker 1 (GPU 1)
   (each API server connects to both engines)
DP coordinator: publishes engine load to the API servers
```

| State | Owner | With TP=2 | With DP=2 |
| --- | --- | --- | --- |
| HTTP connection, tokenization, detokenization | API server | same | per API server |
| Request queue and scheduler state | EngineCore | one | one per engine, not shared |
| KV block bookkeeping | EngineCore | one | one per engine |
| Weights | Worker | sharded | full copy per engine |
| KV memory | Worker | each holds its share | separate per engine |

The key point for operations: DP engines share no KV cache, so a prefix cached
on engine 0 is not a hit on engine 1.

## Check yourself

1. Why can a long prompt raise other requests' ITL?
2. Which raises throughput for a model that already fits on one GPU: TP or DP?
   What would make you choose the other?
3. What happens when KV memory runs out mid-generation?

## Open questions

-
