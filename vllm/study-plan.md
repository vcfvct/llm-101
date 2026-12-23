# vLLM MLOps Study Plan

## Recommended pace

Plan for **10-12 weeks at roughly 8 hours per week**. Progress from the request
flow to production operations; avoid starting with CUDA kernels or NIXL
internals.

| Week | Focus |
| --- | --- |
| 1 | Stage 1 |
| 2 | Stage 2 |
| 3 | Stage 3 |
| 4 | Stage 4 |
| 5 | Stage 5 |
| 6 | Stage 6 |
| 7 | Stage 7 |
| 8 | Stage 8 |
| 9 | Stage 9 |
| 10-11 | Capstone |
| 12 | Buffer and review |

If operations matter most right now, do Stages 1, 3, and 9 plus capstone steps
1-5 first, then return for the internals.

**Hardware:** one GPU covers most labs. `TP=2`, `DP=2`, and real
disaggregated prefill/decode are best with two or more GPUs; without them, keep
those as paper exercises or use mocks.

With a distributed-systems and database background, use these analogies:

| vLLM concept | Familiar systems concept |
| --- | --- |
| API process | Stateless gateway/control plane |
| Engine Core | Scheduler and state coordinator |
| Request queue | Admission queue |
| KV cache | Paged, in-memory working set |
| Block table | Page table |
| Prefix cache | Content-addressed cache |
| KV connector | Replication/offload/storage interface |
| Worker | Stateful GPU execution process |
| Metrics and benchmarks | Capacity planning and SLO feedback |

## Request flow to keep as the north star

```text
HTTP request
  -> API renderer/tokenizer
  -> AsyncLLM / InputProcessor
  -> EngineCoreRequest
  -> DP request routing
  -> Engine Core scheduler
  -> KVCacheManager / block allocation
  -> SchedulerOutput
  -> executor and GPU worker
  -> model runner updates block tables + computes slot mappings
  -> attention backend reads/writes paged KV
  -> sampling
  -> scheduler updates request state
  -> OutputProcessor
  -> streaming API response
```

## Stage 1: Serving mental model

**Goal:** understand how transformer inference differs from training and why
vLLM exists.

Study:

- `docs/design/arch_overview.md`
- `docs/usage/v1_guide.md`
- `docs/getting_started/quickstart.md`

Learn these terms: prefill, decode, TTFT, TPOT, ITL, continuous batching, KV
cache, block allocation, preemption/recompute, TP, PP, DP, and admission
control.

**Lab:** run a small model through offline `LLM` and then `vllm serve`. Send one
short and one long prompt, stream the output, and inspect `/metrics`.

**Milestone:** draw process diagrams for one GPU, `TP=2`, and `DP=2`. Mark which
process owns requests, scheduler state, weights, and KV memory.

## Stage 2: Trace one complete request

**Goal:** follow one request without skipping a layer.

Read in order:

1. `vllm/entrypoints/openai/chat_completion/serving.py`
2. `vllm/v1/engine/async_llm.py`
3. `vllm/v1/engine/core_client.py`
4. `vllm/v1/engine/core.py`
5. `vllm/v1/engine/input_processor.py`
6. `vllm/v1/engine/output_processor.py`

Use `EngineCoreRequest`, `SchedulerOutput`, and `ModelRunnerOutput` as the
contracts separating layers.

**Lab:** give a request a unique ID and locate where tokenization completes,
where it crosses the process boundary, where a scheduler step is created, and
where output becomes text.

**Milestone:** annotate a sequence diagram with process boundaries, data
ownership, synchronization points, and the streaming return path. Explain why
the API process cannot directly modify GPU KV state.

## Stage 3: Scheduling

**Goal:** understand vLLM as a token-budget scheduler.

Read:

- `vllm/v1/core/sched/scheduler.py`, especially `schedule()`
- `vllm/v1/core/sched/output.py`
- `vllm/v1/core/sched/request_queue.py`
- `vllm/v1/core/sched/async_scheduler.py`
- `vllm/v1/request.py`

Important invariants:

- There is no rigid scheduler-level "prefill phase" and "decode phase."
  Requests advance `num_computed_tokens` toward their prompt plus generated or
  speculative tokens.
- Each step spends a token budget, allocates KV blocks, and emits a
  `SchedulerOutput`.
- Running requests are scheduled before waiting ones. This usually favors
  decode, but a running request can also be partway through a chunked prefill.
  Leftover budget goes to waiting requests, unless the step preempted something.
- KV exhaustion causes preemption, progress reset, and later recomputation.
- Async scheduling overlaps CPU scheduling of step `N+1` with GPU execution of
  step `N`. The loop is `step_with_batch_queue()` in `vllm/v1/engine/core.py`;
  `AsyncScheduler` adds the placeholder bookkeeping for not-yet-known tokens.

Inspect these tests:

- `tests/v1/core/test_scheduler.py`
- `tests/v1/core/test_scheduler_e2e.py`
- `tests/v1/core/test_priority_scheduler_random.py`
- `tests/v1/core/test_async_scheduler.py`

**Operational lab:** vary `max_num_batched_tokens`, concurrency, and prompt
length. Correlate queue time, TTFT, ITL, KV usage, and preemption metrics
(skim `docs/usage/metrics.md` now). Use unique prompts or
`--no-enable-prefix-caching` so cache hits do not skew results.

**Milestone:** predict the next two scheduler steps for three requests where
one is decoding, one needs a large prefill chunk, and one cannot obtain KV
blocks.

## Stage 4: PagedAttention and KV memory

**Goal:** understand logical blocks, physical blocks, block tables, and slot
mappings.

Read in order:

1. `vllm/v1/core/kv_cache_manager.py`
2. `vllm/v1/core/block_pool.py`
3. `vllm/v1/core/kv_cache_utils.py`
4. `vllm/v1/worker/gpu/block_table.py`
5. `vllm/v1/attention/ops/paged_attn.py`
6. `vllm/v1/worker/gpu/attn_utils.py`

`docs/design/paged_attention.md` is useful conceptually, but it explicitly
warns that most of its CUDA walkthrough is historical. Learn current behavior
through block management and the selected attention backend.

Build this model:

- A request has a logical sequence of KV blocks.
- The block manager assigns physical block IDs from a pool.
- Physical IDs need not be contiguous.
- A worker keeps a persistent per-request block table; each step the scheduler
  sends only the newly allocated block IDs.
- Slot mapping translates a logical token position into a physical cache slot.
- Attention uses block tables to read cached K/V and slot mappings to write new
  K/V.

**Lab:** with block size 16, map a 53-token request to physical IDs
`[7, 2, 19, 11]`. Add token 54 and identify its block and offset (check: block
3, offset 5, slot `11 × 16 + 5 = 181`). Then simulate block reuse and eviction.

Inspect these tests:

- `tests/v1/core/test_single_type_kv_cache_manager.py`
- `tests/v1/core/test_prefix_caching.py`
- `tests/v1/worker/test_gpu_block_table.py`
- `tests/v1/worker/cpu/test_cpu_block_table.py`

**Milestone:** explain the complete translation:

```text
request token position
  -> logical block + offset
  -> physical block ID from block table
  -> K/V tensor offset
  -> slot used by attention kernel
```

Calculate the approximate KV bytes per token:

```text
2 × layers × local_KV_heads × head_dimension × bytes_per_KV_dtype
```

## Stage 5: Paged memory to attention execution

**Goal:** connect cache state to the model forward pass.

Read:

- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/input_batch.py`
- `vllm/v1/attention/backend.py`
- `vllm/v1/attention/backends/registry.py`
- `docs/design/attention_backends.md`
- One backend such as `vllm/v1/attention/backends/triton_attn.py`

Trace:

1. The model runner receives `SchedulerOutput`.
2. Request state becomes batched tensors.
3. Block tables and slot mappings are assembled.
4. Attention metadata is built.
5. Connector loads start when needed.
6. Attention layers write K/V into physical cache.
7. Attention reads the active request's blocks.
8. Logits are sampled and returned.

Do not start with warp tiling, memory coalescing, or tensor cores. First be able
to state exactly where a backend receives its block table and KV pointers.

**Milestone:** explain why PagedAttention is not the scheduler, and why
`vllm/v1/attention/ops/paged_attn.py` mainly provides cache layout/write
support while actual attention computation lives in backends.

## Stage 6: Prefix caching and routing

**Goal:** distinguish cache-locality routing from scheduling in one engine.

Read:

- `docs/design/prefix_caching.md`
- `docs/serving/data_parallel_deployment.md`
- `vllm/v1/core/kv_cache_manager.py::get_computed_blocks()`
- `vllm/v1/engine/core_client.py::DPLBAsyncMPClient.get_core_engine_for_request()`
- `vllm/v1/engine/coordinator.py`

Do not conflate these routing concepts:

1. **API/DP routing:** choose a data-parallel engine.
2. **P/D routing:** choose prefill and decode instances.
3. **MoE routing:** choose experts inside a model layer.
4. **Attention-backend routing:** select a compatible kernel implementation.

Internal DP load balancing combines waiting/running counts, local in-flight
counts, and a penalty for waiting behind KV pressure. An explicit
`data_parallel_rank` (the `X-data-parallel-rank` HTTP header) can pin affinity.
It is not currently a full prefix-cache-aware external router. Also read the
hybrid and external load-balancing sections of the DP deployment guide, where
routing moves partly or fully outside vLLM.

**Lab:** inspect `tests/v1/engine/test_engine_core_client.py`. Build a toy
router comparing least-requests, KV-pressure-weighted, and prefix-hash-affinity
policies.

**Milestone:** explain the conflict between load balance and prefix locality,
including why an unloaded cache miss can sometimes beat an overloaded cache
hit.

## Stage 7: KV connectors and offload

**Goal:** understand the scheduler/worker split and asynchronous cache-transfer
lifecycle.

Start with:

- `vllm/distributed/kv_transfer/kv_connector/v1/base.py`
- `vllm/distributed/kv_transfer/kv_connector/factory.py`
- `tests/v1/kv_connector/unit/test_scheduler_kv_connector_override.py`

Separate the two sides:

- **Scheduler side:** lookup matches, allocate blocks, describe work in
  metadata, track completion, retain/free blocks, and publish transfer
  parameters.
- **Worker side:** register cache memory, load, wait per layer, save per
  layer, await completion, and report failures.

Critical methods:

- `get_num_new_matched_tokens()`
- `update_state_after_alloc()`
- `build_connector_meta()`
- `start_load_kv()` and `wait_for_layer_load()`
- `save_kv_layer()` and `wait_for_save()`
- `update_connector_output()`
- `request_finished()` and `get_finished()`, which together delay block frees
- `get_block_ids_with_load_errors()`

Study in increasing complexity:

1. `ExampleConnector`
2. `SimpleCPUOffloadConnector`
3. `OffloadingConnector`
4. NIXL
5. `MultiConnector`

Read:

- `docs/features/kv_offloading_usage.md`
- `docs/features/disagg_prefill.md`

**Lab:** inspect
`tests/v1/kv_connector/unit/test_kv_load_failure_recovery.py`. Track which
component owns each block during lookup, allocation, in-flight transfer,
completion, and cleanup.

**Milestone:** create a connector state machine for hit, miss, async transfer,
partial failure, recompute, abort, and safe reuse. The primary correctness
invariant is that a physical block must not be reclaimed while a connector is
reading or writing it.

## Stage 8: Disaggregated prefill/decode

**Goal:** reason about vLLM instances as a distributed serving topology.

Study:

- `docs/features/disagg_prefill.md`
- `docs/design/nixl_kv_cache_lease.md`
- `docs/design/nixl_kv_push_connector.md`
- `vllm/distributed/kv_transfer/kv_connector/v1/nixl/`

Master this lifecycle:

1. A router sends a request to prefill.
2. Prefill produces prompt KV.
3. The connector publishes transfer metadata through `kv_transfer_params`.
4. The router dispatches decode to another engine.
5. Decode allocates destination blocks and pulls or receives KV.
6. Transfer completion releases producer retention.
7. Decode continues generation.
8. Load failure follows `kv_load_failure_policy`: `fail` (default) or
   `recompute`.

Also study push versus pull transfer, lease expiry, bidirectional multi-turn
transfer, checksums, topology compatibility, and clock-skew handling.

**Lab:** start with `ExampleConnector` or a mocked two-engine lifecycle. Use
real NIXL/RDMA only after the state machine is clear.

**Milestone:** explain every major failure point: router timeout, producer
failure, unreachable consumer, partial transfer, lease expiry, invalid
metadata, full decode KV, and checksum mismatch.

## Stage 9: MLOps, observability, and capacity planning

**Goal:** turn code knowledge into repeatable deployment decisions.

Study:

- `docs/usage/metrics.md`
- `docs/benchmarking/README.md`
- `docs/benchmarking/cli.md`
- `docs/benchmarking/sweeps.md`
- `docs/configuration/optimization.md`
- `docs/deployment/k8s.md`
- `docs/deployment/nginx.md`
- `docs/usage/security.md`
- `docs/usage/troubleshooting.md`

Know the main capacity and safety knobs: `--gpu-memory-utilization`,
`--max-model-len`, `--max-num-seqs`, `--max-num-batched-tokens`,
`--max-num-queued-reqs`, and `--max-num-queued-tokens`. Cover model-weight
caching and startup time, readiness via `/health`, API authentication, and
keeping internal DP/KV-transfer ports off untrusted networks.

Track (vLLM `/metrics` provides most of these; GPU utilization and memory need
a separate exporter such as NVIDIA DCGM):

- TTFT, ITL/TPOT, and end-to-end latency
- Queue depth and queue time
- Running and waiting requests
- Prompt and generation throughput
- KV utilization and eviction
- Prefix hits by source
- Preemption count
- Connector transfer latency and failures
- GPU utilization and memory
- Admission rejection and health

Use a controlled benchmark protocol:

- Change one parameter at a time.
- Keep model, backend, and hardware fixed.
- Separate cold-cache and warm-cache runs.
- Repeat enough runs for stable results.
- Report p50/p95/p99, not only averages.

Initial benchmark matrix:

- Single versus concurrent requests
- Short versus long prompts
- Shared-prefix versus unique prompts
- Default versus tuned chunked prefill
- Prefix caching on versus off
- TP versus DP when hardware permits
- Aggregated versus simulated offload/disaggregated topology

**Milestone:** write a runbook with sizing, autoscaling inputs, admission
limits, saturation signals, rollback conditions, and expected handling for GPU
OOM, scheduler backlog, connector failure, unhealthy rank, and rolling
upgrade.

## Capstone project

Build and defend a production-like stack for one small model:

1. Deploy one server with health checks, Prometheus metrics, and a reverse
   proxy.
2. Run `vllm bench serve` for short chat traffic, long shared-prefix prompts,
   and mixed prefill/decode traffic.
3. Establish p50/p95/p99 TTFT, ITL, throughput, and queue-time baselines.
4. Reduce KV capacity (for example with `--num-gpu-blocks-override`) until
   preemption is visible, then tune concurrency and token budget.
5. Prefix caching is on by default: compare against
   `--no-enable-prefix-caching` on shared-prefix traffic.
6. Run a second server replica behind a router and compare random,
   least-connections, and prefix-aware policies. Nginx covers the first two;
   prefix-aware needs your toy router or an external one. Compare with vLLM's
   built-in DP load balancing.
7. Add CPU offload or a test connector and document state ownership and failure
   recovery.
8. Demonstrate disaggregated prefill/decode if hardware permits.
9. Produce an architecture diagram, capacity model, SLO dashboard, tuning
   table, and failure runbook.

## Completion checklist

You have completed the core learning path when you can answer:

- Why does vLLM schedule tokens instead of whole requests?
- Why can requests share cached prefixes without sharing request objects?
- What is allocated by the CPU scheduler, and what stores data on GPU?
- How does a token position become a physical cache slot?
- Which component decides preemption, and which frees blocks?
- Why must connector-held blocks outlive a finished generation request?
- What distinguishes DP, MoE, and KV-transfer routing?
- Why can cache-aware routing improve throughput but worsen utilization?
- When does a remote-KV failure fail the request, and what is recomputed if
  the policy is `recompute`?
- Which metrics separate compute, KV-memory, and admission saturation?

The key ordering is: **request flow, scheduler, and block manager first;
attention kernels and NIXL internals later**. This prevents cache-correctness
problems from being mistaken for kernel-performance problems.
