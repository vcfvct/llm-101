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

Run from `02_vllm_mlops/stage-01-lab/`.

**Offline:**

```bash
env VLLM_CPU_KVCACHE_SPACE=1 LD_LIBRARY_PATH=$HOME/.venvs/vllm-study/syslib \
  ~/.venvs/vllm-study/bin/python offline.py
```

`VLLM_CPU_KVCACHE_SPACE` is the KV cache size in GiB.

**Server** (terminal 1):

```bash
env VLLM_CPU_KVCACHE_SPACE=1 LD_LIBRARY_PATH=$HOME/.venvs/vllm-study/syslib \
  ~/.venvs/vllm-study/bin/vllm serve facebook/opt-125m \
  --max-model-len 1024 --host 127.0.0.1
```

**Client** (terminal 2), run it twice. A `DeprecationWarning` from the OpenAI
client is harmless.

```bash
~/.venvs/vllm-study/bin/python stream.py
curl -s localhost:8000/metrics | grep -E '^vllm:(num_requests|kv_cache|prefix_cache|prompt_tokens_total|generation_tokens_total)'
ps -eo pid,ppid,rss,cmd | grep -iE 'vllm' | grep -v grep
```

### Reference results (WSL2, Arm64 CPU, 2026-12-23)

`opt-125m` is a base model, so expect repetitive text.

| Run | Prompt | TTFT | Mean ITL |
| --- | --- | --- | --- |
| 1st | short | 365 ms | 12.2 ms |
| 1st | long | 289 ms | 12.3 ms |
| 2nd | short | 71 ms | 11.6 ms |
| 2nd | long | 98 ms | 11.1 ms |

- Run 2 has much lower TTFT. Likely causes are first-request warmup and, for the
  long prompt, prefix caching (on by default). This test cannot separate them.
- `prefix_cache_hits_total` was 640 of 1456 queried tokens after two runs.
- ITL barely depends on prompt length here. Both requests decode in one batch.
- RSS: API server 0.9 GB, EngineCore 0.65 GB, worker 2.2 GB.
- These are CPU numbers from a tiny sample. Don't use them for sizing.

### My observations

- 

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

The CPU lab shows 3 processes (`vllm serve`, `VLLM::EngineCore`,
`VLLM::Worker`) because the CPU platform forces the multiprocess executor
(`vllm/platforms/cpu.py`). The default is set in `vllm/config/parallel.py`.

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
