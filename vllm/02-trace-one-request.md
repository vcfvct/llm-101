# Stage 2: Trace one complete request

Reading (vLLM v0.35.0):

1. `vllm/entrypoints/openai/chat_completion/serving.py`
2. `vllm/v1/engine/async_llm.py`
3. `vllm/v1/engine/core_client.py`
4. `vllm/v1/engine/core.py`
5. `vllm/v1/engine/input_processor.py`
6. `vllm/v1/engine/output_processor.py`

## Request path

```text
API process                                      EngineCore process
-----------                                      ------------------
HTTP chat request
  -> render_chat_request()
  -> chat template + tokenization
  -> EngineInput
  -> AsyncLLM.generate()
  -> InputProcessor.process_inputs()
  -> EngineCoreRequest
  -> OutputProcessor.add_request()
  -> AsyncMPClient.add_request_async()
  -- ZMQ ADD ----------------------------------> preprocess_add_request()
                                                  -> Request
                                                  -> scheduler.add_request()
                                                  -> scheduler.schedule()
                                                  -> SchedulerOutput
                                                  -> executor / GPU worker
                                                  -> ModelRunnerOutput
                                                  -> scheduler.update_from_output()
                                                  -> EngineCoreOutput(s)
  <-- ZMQ EngineCoreOutputs -------------------- output socket thread
  -> OutputProcessor.process_outputs()
  -> incremental detokenization
  -> RequestOutput
  -> per-request output queue
  -> AsyncLLM.generate() iterator
  -> OpenAI stream chunk
  -> SSE response
```

## Boundary contracts

| Contract | Producer -> consumer | Purpose |
| --- | --- | --- |
| `EngineCoreRequest` | API input processing -> EngineCore input thread | Token IDs, sampling/pooling parameters, arrival and request identity, routing and cache metadata |
| `SchedulerOutput` | Scheduler -> executor and GPU workers | New/cached request data, scheduled token counts, finished IDs, and KV allocation metadata |
| `ModelRunnerOutput` | GPU worker -> EngineCore | Sampled token IDs plus logprobs and optional connector or pooling output |
| `EngineCoreOutput(s)` | EngineCore -> API process | Per-request token deltas, finish state, errors, cache statistics, and scheduler events |
| `RequestOutput` | Output processor -> API renderer | Incrementally detokenized text/tokens and public request metadata |

The request ID has two related forms. The OpenAI layer wraps the supplied ID as
`chatcmpl-{id}`; that becomes `external_req_id`. Unless randomization is
disabled, the scheduler-facing `request_id` then gets an eight-character
random suffix. Correlate the shared `chatcmpl-stage2-...` substring rather than
expecting exact equality.

## Ownership and synchronization

- The API process owns HTTP rendering, rendered/tokenized input, output
  detokenization, and the per-request asyncio queue. Its tokenizer and
  `OutputProcessor` state do not live in EngineCore.
- EngineCore owns the scheduler, logical request progress, and the process-side
  KV cache manager. The GPU worker owns physical model weights and KV storage.
- Registration in `OutputProcessor` happens before the ZMQ send so an unusually
  fast result cannot arrive before local request state exists.
- A successful ZMQ send means EngineCore has received a process message only in
  the transport sense; it does not mean the request is scheduled. The next
  synchronization point is `SchedulerOutput`, created by a scheduler step.
- EngineCore waits on the model-execution future and only then consumes a
  `ModelRunnerOutput`. The API process independently waits on its asyncio output
  queue, allowing it to serve other requests while the GPU step runs.
- Streaming text is not produced by the worker. It is produced by the API
  process from token deltas after `IncrementalDetokenizer` reconstructs UTF-8
  text safely across token boundaries.

The API process cannot directly modify GPU KV state because that state is
private to the worker address space. More importantly, physical KV access is
not its responsibility:

- The scheduler decides **when** tokens run and allocates logical block IDs.
- `KVCacheManager` owns the scheduler's logical block/accounting state.
- The model runner/worker owns the GPU tensors and block tables used by
  attention.
- The API process only describes work through `EngineCoreRequest` and consumes
  token results. It has neither a Python reference to the GPU tensors nor
  authority to reserve, move, preempt, or free their blocks.

The separation is required for correctness. Giving an HTTP task a direct KV
handle would let request cancellation, retries, or concurrent streams race the
scheduler's allocation and lifetime bookkeeping. It would also bypass
priority, token-budget, prefix-cache, preemption, and connector policies. The
API process asks EngineCore to add or abort a request; EngineCore serializes
that change through scheduler state, and only the worker updates physical GPU
KV during a scheduled model step.

## Lab

Start the same Stage 1 server with request logging:

```bash
VLLM_LOGGING_LEVEL=DEBUG \
VLLM_REQUEST_BODY_LOG_LEVEL=DEBUG \
~/.venvs/vllm-study-gpu/bin/vllm serve Qwen/Qwen3.5-0.8B \
  --language-model-only --dtype float16 --max-model-len 1024 \
  --max-num-seqs 16 --gpu-memory-utilization 0.90 --host 127.0.0.1 \
  --enable-log-requests --enable-log-outputs
```

Then run the unique-ID probe:

```bash
~/.venvs/vllm-study-gpu/bin/python stage-02-lab/trace_request.py
```

Follow the printed `external_id` in server logs. Useful source breakpoints are:

1. `InputProcessor.process_inputs()` at the `EngineCoreRequest` construction:
   tokenization is complete and prompt token IDs are available.
2. `AsyncMPClient.add_request_async()`: the request crosses the API/EngineCore
   process boundary.
3. `EngineCore.step()` or `step_with_batch_queue()` at
   `scheduler.schedule()`: a token budget and `SchedulerOutput` are created.
4. `OutputProcessor.process_outputs()` at `detokenizer.update()`: returned
   token IDs become text.

The request logger normally provides only the API-side portion:

```text
Request chatcmpl-stage2-... details: prompt: ..., prompt_token_ids: [...]
Received request chatcmpl-stage2-...: params: ...
Added request chatcmpl-stage2-...-<random suffix>.
```

The first two lines use the public ID. The `Added request` line uses the
internal randomized ID. The suffix is expected; grep for the unique
`stage2-...` value instead of the complete string:

```bash
grep --line-buffered 'stage2-' /path/to/server.log
```

`--enable-log-outputs` is independent of `--enable-log-requests`. Without it,
the request path logs stop at `Added request`; with it, streaming text deltas
and generated token IDs are logged as they reach the OpenAI output adapter.

`SchedulerOutput` and `ModelRunnerOutput` are in-memory step contracts, not
default log messages. Likewise, `EngineCoreOutput` is transported over ZMQ and
is only logged if a developer temporarily instruments those call sites. Seeing
none of those class names in normal debug output is expected. To complete the
runtime milestone, put breakpoints at the locations below and inspect the
expressions shown:

| Breakpoint | Expression |
| --- | --- |
| `EngineCore.step()` after `scheduler.schedule()` | `scheduler_output.num_scheduled_tokens` |
| `EngineCore.step()` after the output future resolves | `model_output.req_ids`, `model_output.sampled_token_ids` |
| `EngineCore.step()` after `update_from_output()` | `engine_core_outputs` |
| `OutputProcessor.process_outputs()` after `detokenizer.update()` | `engine_core_output.new_token_ids`, updated text |

The client probe exposes the API side of the final two boundaries: each stream
chunk prints both `token_ids` and detokenized `text`, and the first chunk prints
the response ID and prompt token IDs. It cannot inspect EngineCore-private
objects from a different process.

## Synchronization points

```text
API process                                      EngineCore process
-----------                                      ------------------
render request
  [A] tokenize and build EngineCoreRequest
register OutputProcessor state
  [B] await ZMQ ADD send ---------------------> input ZMQ thread
                                                [C] preprocess + enqueue Request
                                                [D] scheduler.schedule()
                                                    allocate KV / produce SchedulerOutput
                                                submit worker future
                                                [E] await model_output future
                                                update scheduler
                                                enqueue EngineCoreOutputs
  output ZMQ task <--------------------------- [F] send serialized output
  [G] await outputs queue
  OutputProcessor detokenizes
  put RequestOutput in per-request queue
  [H] AsyncLLM.generate() awaits request queue
  OpenAI adapter serializes SSE
  [I] HTTP client receives next chunk
```

| Point | Synchronizes / waits for | What is not guaranteed yet |
| --- | --- | --- |
| A: rendering/tokenization | Complete prompt representation exists before engine admission | Nothing has entered the scheduler |
| B: `add_request_async()` | ZMQ send completes from the API task's perspective | No scheduler admission acknowledgement; EngineCore may not have received or processed it |
| C: input processing | EngineCore has deserialized and converted the request to scheduler `Request` | No KV blocks or token budget are assigned yet |
| D: `scheduler.schedule()` | Scheduler state and KV allocation are fixed for this step in `SchedulerOutput` | GPU work has not completed |
| E: model future | EngineCore waits for worker execution/sampling to return `ModelRunnerOutput` | Output has not crossed back to the API |
| F: EngineCore output send | Result is serialized by the output thread to the selected API client | The request's `OutputProcessor` may not have consumed it yet |
| G: API output-handler queue | `AsyncLLM` receives `EngineCoreOutputs` on its background task | Text has not been detokenized yet |
| H: per-request queue | `AsyncLLM.generate()` receives a `RequestOutput` produced by the output processor | The network client has not received it |
| I: SSE chunk | The caller receives one OpenAI chunk | More chunks/final completion may follow |

Two ownership details matter:

- `OutputProcessor.add_request()` happens **before** point B. This ordering is
  the local race-prevention mechanism: a fast EngineCore result can be matched
  to request state immediately when it returns.
- In `step_with_batch_queue()`, points D and E are overlapped across steps.
  EngineCore may schedule step `N+1` while the future for step `N` is still
  running. That is why the STAGE2 log lines are not necessarily a
  chronological call stack. `batch_queue` preserves result consumption order.

## Captured example

For `stage2-d32177320da1`, the server produced:

```text
Request stage2-d32177320da1 JSON body: ...
Request chatcmpl-stage2-d32177320da1 details: ... prompt_token_ids: [25 IDs]
Received request chatcmpl-stage2-d32177320da1: params: ...
Added request chatcmpl-stage2-d32177320da1-a804c1a6.
EngineCore loop active.
```

This verifies:

1. The HTTP body reached the API process with the caller's ID.
2. Chat rendering and tokenization completed in the API process. The prompt
   became 25 token IDs.
3. The OpenAI layer changed the public ID to
   `chatcmpl-stage2-d32177320da1`.
4. `InputProcessor.assign_request_id()` appended the internal suffix
   `-a804c1a6`, then `AsyncLLM` sent that request over ZMQ.
5. `EngineCore loop active` shows the EngineCore process woke to handle work.

It does **not** mean the first 25 prompt tokens were scheduled in one step, and
it does not expose `new_token_ids`: those values must be observed in a
breakpoint or in the client/output logger after the worker result returns.

## Observed asynchronous completion

A later run added logging at both contracts in `step_with_batch_queue()`:

```text
STAGE2 worker: req_ids=[...] sampled_token_ids=[[11106]]
Generated response ... output_token_ids: [11106]
Generated response ... output: ' Language', finish_reason: length
STAGE2 schedule: {}
STAGE2 worker: req_ids=[] sampled_token_ids=[]
Generated response ... (streaming complete) ...
```

The worker's sampled token ID `11106` became the API-visible token ID `11106`
and detokenized stream text ` Language`. The real termination reason is
`length`; vLLM reached the requested `max_tokens=48`.

`STAGE2 schedule: {}` is not a failed request. Once the previous step finished
and the request reached its stop condition, the scheduler had no token work for
that request. In `step_with_batch_queue()`, an empty scheduler step can still
pass through the executor, which explains `req_ids=[]` and
`sampled_token_ids=[]`.

The final `finish_reason: streaming_complete` is an output-logging label added
by the OpenAI adapter after the stream ends. It is not the model's
`FinishReason`, so do not confuse it with the preceding `length`.

Async scheduling also means log order is not a single synchronous stack trace.
The API may finish detokenizing and logging a token while EngineCore is already
scheduling or awaiting another queued step. Correlate by request ID and token
ID rather than relying on adjacent log lines.

## Milestone notes

- [x] Correlate the public and randomized request IDs in API logs.
- [x] Locate the 25-token output of chat rendering/tokenization.
- [x] In EngineCore logging, record a scheduled token count and
  generated-token delta.
- [x] With `--enable-log-outputs`, correlate generated token IDs with streamed
  text.
- [x] Annotate synchronization points on the sequence above.
- [x] Explain why API code has no direct KV-cache handle.

## Status

Complete. The request was correlated from HTTP body and tokenization through
ZMQ, EngineCore scheduling, worker output, detokenization, and the streaming
response. The public/internal request IDs, synchronization points, async empty
steps, and API/worker KV ownership boundaries were verified.
