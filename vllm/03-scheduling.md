# Stage 3: Scheduling

Status: **complete**. Stage 2's trace is complete; this stage starts at the
EngineCore scheduler and follows a token budget through KV allocation.

Reading (vLLM source checkout `c966421`, 2026-12-23; lab wheel `v0.35.0`):

1. `vllm/v1/core/sched/scheduler.py`: `schedule()`, `_preempt_request()`,
   `_update_after_schedule()`, and `update_from_output()`
2. `vllm/v1/core/sched/output.py`: `SchedulerOutput`, `NewRequestData`,
   `CachedRequestData`
3. `vllm/v1/core/sched/request_queue.py`: FCFS and priority queues
4. `vllm/v1/core/sched/async_scheduler.py`: output placeholders
5. `vllm/v1/request.py`: `num_tokens`, `num_tokens_with_spec`,
   `num_computed_tokens`, and request status

## The scheduling loop

There is no scheduler-wide "prefill phase" followed by a "decode phase."
Every step tries to advance each selected request's `num_computed_tokens`
toward `num_tokens_with_spec`, which is prompt IDs plus output IDs plus
speculative IDs. In ordinary generation a running decode has one token to
compute, while a running chunked prefill may still have hundreds.

| Order | What happens |
| --- | --- |
| 1 | Start from the token and input budgets; running requests are considered first. |
| 2 | For each running request, calculate outstanding work, apply the remaining budget and other caps, and call `KVCacheManager.allocate_slots()`. |
| 3 | If allocation fails, choose a running victim (FCFS: last running request; priority: highest `priority` value, latest arrival on a tie) and preempt it. A request can be preempted only if its blocks can be freed. |
| 4 | If no running request was preempted and admission is not paused, consider waiting requests in queue order, subject to remaining token and active-request slots, KV allocation, and policy-specific checks. |
| 5 | Emit `SchedulerOutput` and advance scheduler-side `num_computed_tokens` after building it. `update_from_output()` later reconciles actual worker output. |

`max_num_batched_tokens` is the per-step token budget; `max_num_seqs` limits
sequences (and is the default admission limit). In the source checkout,
`max_num_active_seqs` can independently cap admission, and
`max_num_scheduled_tokens` can further cap issued tokens. A newly admitted
request appears as `scheduled_new_reqs` with its prompt and block IDs; a
previously scheduled running request appears in `scheduled_cached_reqs` with
only the delta (including newly allocated block IDs). A resumed preempted
request is sent as a new request again because its worker state was discarded.

Running requests are usually decode-heavy, but not necessarily: an incomplete
prefill is also running. `long_prefill_token_threshold` can cap a single
request's chunk when other requests exist; a lone long prefill is allowed the
whole budget. The threshold is disabled by default. With chunked prefill
disabled, the scheduler does not admit a prompt if it cannot fit in the
remaining budget, and it does not skip that head request to admit later ones.

### KV exhaustion and preemption

A waiting request that cannot allocate KV blocks is not itself preempted: it
stays waiting, and waiting admission stops for that step. Running requests
can be victims when allocation fails for a running request. Under FCFS the
last running request is selected; under priority scheduling, a larger priority
number is worse (smaller runs first), with later arrival breaking ties.

`_preempt_request()` frees scheduler-managed blocks, discards request-local
encoder/cache state, resets `num_computed_tokens` to zero, clears speculative
tokens/placeholders, increments `num_preemptions`, and puts it back in the
waiting queue. In FCFS it is prepended; priority ordering is not overridden
by prepend. The request resumes with its original prompt and previously
generated output IDs, so the latter are not necessarily regenerated; the
cached KV state is recomputed. Prefix-cache hits and connector behavior can
change what must be recomputed. The source scheduler also explicitly defers
preemption when a connector has pending block frees.

### Async scheduling

`EngineCore.step_with_batch_queue()` can submit step `N` without blocking,
then schedule `N+1` while `N` is still executing. It queues futures and
consumes outputs in order; filling the queue takes precedence over waiting for
the next output. `AsyncScheduler` adds `num_output_placeholders` for
not-yet-known sampled/speculative tokens (and `-1` draft placeholders), so the
next step can move forward without seeing real token IDs. It does not add
placeholders for a non-final prefill chunk. `update_from_output()` reconciles
the placeholders with actual output, speculative acceptance, and stopping.
This is optimistic scheduler bookkeeping, not separate GPU KV ownership.

## Milestone: predict two steps

Try to fill in the table before reading the answer below. Assume ordinary
generation without speculative decoding, FCFS, chunked prefill enabled, no
prefix cache or connector, a global budget of **8 tokens**, and enough
request slots. A is already decoding and has room in its current KV block; B
is a 24-token prompt, and C is waiting but cannot allocate its KV blocks.
Assume B can process its first 14 tokens without needing a new block beyond
what it already holds, and that A and B remain running. Treat these as two
successive scheduler steps with no extra arrivals.

| Step | A (decode) | B (prefill) | C (waiting) |
| --- | --- | --- | --- |
| N | ? | ? | ? |
| N+1 | ? | ? | ? |

<details>
<summary>My prediction and answer</summary>

| Step | A (decode) | B (prefill) | C (waiting) |
| --- | --- | --- | --- |
| N | 1 token; an output is sampled | 7 prompt tokens; `num_computed_tokens=7` | 0; allocation fails, so waiting admission stops |
| N+1 | 1 token; another output is sampled | 7 prompt tokens; `num_computed_tokens=14` | 0; still cannot allocate KV |

The running requests consume the full budget in each step. C is not
automatically preempted or admitted; the waiting branch only starts when no
running preemption occurred and is subject to remaining budget and KV
availability. If B subsequently needs a new block and none is available, the
running-allocation failure path can preempt a running request (FCFS: B if it
is last), not C merely because C is waiting. If A finishes and frees enough KV,
or B's tokens are finished and budget remains, C can be retried; these are
different outcomes from the assumptions above.

</details>

## Operational lab

Use the GPU setup in [`README.md`](README.md). The existing Stage 2 server is
fine for an initial client smoke test, but for controlled comparisons restart
it with `--disable-prefix-caching` and explicitly select the token budget.
Use a single server and do not send other traffic while collecting metrics.

```bash
~/.venvs/vllm-study-gpu/bin/vllm serve Qwen/Qwen3.5-0.8B \
  --language-model-only --dtype float16 --max-model-len 1024 \
  --max-num-seqs 16 --gpu-memory-utilization 0.90 --host 127.0.0.1 \
  --max-num-batched-tokens 256 --disable-prefix-caching
```

Run each command separately; the probe reports JSON for one batch. The text
before each repeated sentence includes a unique run/request ID; the prompt
token counts are reported in the output rather than assumed from `--prompt-repeats`.
The chat template adds tokens; `48` repeats is intended to stay within 1,024
tokens for this model. The polling interval and batch size are configurable.

```bash
# Baseline
~/.venvs/vllm-study-gpu/bin/python stage-03-lab/scheduling_probe.py \
  --concurrency 1 --requests 1 --prompt-repeats 0

# Vary only concurrency (same budget, same prompt)
~/.venvs/vllm-study-gpu/bin/python stage-03-lab/scheduling_probe.py \
  --concurrency 8 --requests 8 --prompt-repeats 0

# Vary only prompt length relative to the concurrency=8 run
~/.venvs/vllm-study-gpu/bin/python stage-03-lab/scheduling_probe.py \
  --concurrency 8 --requests 8 --prompt-repeats 48

# Restart at budget 64, then repeat the same 8-request long-prompt run
~/.venvs/vllm-study-gpu/bin/python stage-03-lab/scheduling_probe.py \
  --concurrency 8 --requests 8 --prompt-repeats 48
```

Use `--max-num-batched-tokens 64` for the second server configuration and
repeat each comparison enough times to see stable p50/p95/p99 values.
`--max-num-seqs 16` stays fixed: it is separate from client concurrency.
`--disable-prefix-caching` isolates scheduling from local cache hits (the
wheel's boolean-flag spelling; `--no-enable-prefix-caching` is not accepted
by that wheel).
An optional pressure experiment is to restart with fewer physical KV blocks
using `--num-gpu-blocks-override` (source and wheel both expose it); do not
lower it blindly, and use `--max-num-seqs 16` as above for this hybrid model.
The probe reports preemptions since it started; zero is a valid result and
does not prove the configuration cannot preempt.

### Metrics and interpretation

| Signal | Probe field | Meaning |
| --- | --- | --- |
| Client TTFT | `client_seconds.ttft` | HTTP request to first nonempty streamed token (includes queueing and transport) |
| Client ITL | `client_seconds.itl` | Gaps between client-visible token chunks; not a per-token worker trace |
| End-to-end | `client_seconds.elapsed` | Client time through stream completion |
| Queue time | `server.queue` | Engine histogram: first queued event to first scheduled event |
| Server TTFT / ITL | `server.ttft` / `server.itl` | Engine-side histogram deltas and means; compare with client timing |
| Running / waiting / KV | `sampled_peaks` | Maximum gauges sampled at `--poll-interval`; not guaranteed to catch a sub-interval spike |
| Preemptions | `preemptions` | Difference in `vllm:num_preemptions_total` over the run |

For queue time, `server.queue.count` must match `--requests` for an isolated
run; a mismatch means there was other traffic or a metric collection issue.
ITL histogram counts are token gaps, not requests. KV usage is the fraction
of active blocks, not reserved GPU VRAM or the prefix-cache LRU pool.
Client p95/p99 are weak for eight requests; use repeated, larger batches for
capacity decisions. The probe is for local learning, not production sizing.

### Smoke-test observations

The existing Stage 2 server was still running, with no explicit token budget
and default prefix caching; these are smoke observations, not controlled
budget comparisons. The probe used `--max-tokens 8`, and all requests finished
with `length`.

| Traffic | Prompt tokens/request | Mean client TTFT | Mean client ITL | Mean server queue | Sampled peak KV | Preemptions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 short request | 36 | 316 ms | 21 ms | 0.24 ms | 9.3% | 0 |
| 8 short requests | 35 | 1,372 ms | 316 ms | 0.07 ms | 74.4% | 0 |
| 8 long requests | 614 | 11,758 ms | 1,179 ms | 4,074 ms | 100% | 0 |

The long batch had a sampled peak of 3 waiting requests versus 0 for the short
batch; the scheduler exposed 8 running requests at peak in both batches.
The 100% KV gauge did not imply preemption: there were no preemptions in that
run. The concurrent short-prompt queue mean is not directly comparable to the
single request's because the requests were not replicated and the server had
already handled other traffic; for an actual comparison, restart with prefix
caching disabled and repeat.

### Budget comparison

The following runs used `--max-tokens 32` and all finished with `stop`.
The earlier 8-request run was before the explicit 64-token budget; the
observed earlier server command did not set `--max-num-batched-tokens` or
disable prefix caching. The v0.35.0 OpenAI-server default for this T500 is
2048 tokens. The 64-token server was explicitly launched with
`--disable-prefix-caching`. The prompts carry unique request IDs, but this is
not a strictly single-variable comparison; an explicit 256-versus-64 rerun
with identical prefix settings would isolate the token-budget knob further.

| Traffic | Prompt tokens/request | Mean client TTFT | Mean client ITL | Mean server queue | Sampled peak running / waiting | Sampled peak KV | Preemptions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 short request, earlier server | 34 | 292 ms | 21.5 ms | 0.025 ms | 1 / 0 | 3.6% | 0 |
| 1 long request, earlier server | 613 | 2,343 ms | 21.8 ms | 0.018 ms | 1 / 0 | 4.5% | 0 |
| 8 long requests, earlier server | 611 | 11,158 ms | 658 ms | 6,947 ms | 8 / 7 | 34.8% | 0 |
| 8 long requests, budget 64 | 611 | 13,306 ms | 287 ms | 9,687 ms | 3 / 7 | 11.0% | 0 |

At budget 64, mean client TTFT increased by about 2.15 s and mean queue time
by about 2.74 s relative to the earlier run, while mean ITL dropped from
658 ms to 287 ms. The client ITL median dropped from 980 ms to 316 ms; the
server-side mean ITL also dropped, from 658 ms to 287 ms. Mean elapsed fell
from 21.02 s to 17.28 s, but output lengths differed: the earlier run
produced 16 tokens per request; the 64-token run produced 13 for three
requests and 16 for five. The 64-token run's 111 gaps are consistent with
119 output tokens across eight requests.

**This illustrates a tradeoff: a smaller budget can give decode requests more frequent opportunities while long prefills spend longer in the queue and before first token. The 64-token run still had `--max-num-seqs 16`; a sampled peak of three running requests does not mean the configured sequence cap was three. Peaks are sampled separately and can miss short spikes. No preemptions were observed in either run; KV exhaustion is not needed to explain these latencies. The p95/p99 values from eight requests are not production tail estimates.**

## Check yourself

1. Why can a running prefill chunk delay another request's decode?
2. Why does an empty `num_scheduled_tokens` output not necessarily mean the
   engine has finished or that a request failed?
3. Why does preemption reset computed progress but not necessarily discard
   sampled output tokens from the request?
4. How does async scheduling keep step `N+1` useful when step `N` has not
   supplied its sampled token IDs yet?

## Milestone checklist

- [x] Read the scheduler, queues, output contract, request state, and async
  scheduling source.
- [x] Run the budget/concurrency/prompt comparisons and record measured results.
- [x] Predict the next two scheduler steps for decoding, chunked prefill, and
  a request unable to obtain KV blocks.
- [x] Inspect the four scheduler test files.
- [ ] Optional: rerun explicit budgets 256 and 64 with identical prefix
  settings, or run focused upstream scheduler tests when dependencies are
  available.
