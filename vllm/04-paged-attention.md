# Stage 4: PagedAttention and KV memory

Status: **in progress**. Reading: vLLM source checkout `c966421` (2026-12-23).

Read in order:

1. `vllm/v1/core/kv_cache_manager.py`: `KVCacheBlocks`, `get_computed_blocks()`,
   `allocate_slots()`, `free()`.
2. `vllm/v1/core/block_pool.py`: `BlockPool`, `get_new_blocks()`, `touch()`,
   `free_blocks()`, `evict_blocks()`.
3. `vllm/v1/core/kv_cache_utils.py`: `KVCacheBlock`, `FreeKVCacheBlockQueue`,
   `hash_block_tokens()`.
4. `vllm/v1/worker/gpu/block_table.py`: `BlockTables.append_block_ids()`,
   `gather_block_tables()`, `compute_slot_mappings()`.
5. `vllm/v1/attention/ops/paged_attn.py`: `split_kv_cache()` and
   `write_to_paged_cache()`.
6. `vllm/v1/worker/gpu/attn_utils.py`: `init_kv_cache()`, `bind_kv_caches()`,
   `build_slot_mappings_by_layer()`, `build_attn_metadata()`.

`docs/design/paged_attention.md` is useful for the conceptual model, but
explicitly says its CUDA walkthrough is historical and the old kernel no
longer exists. The current attention computation lives in backends, not in
the `paged_attn.py` layout/write helper. For a concrete current backend, see
`vllm/v1/attention/backends/triton_attn.py`: it builds backend metadata from
the block table, uses it for attention, and writes K/V through its own
reshape/cache helper with a slot mapping.

## Logical to physical to tensor

```text
request token position p (zero-based)
  -> logical block p // block_size, offset p % block_size
  -> physical block ID = request block table[logical block]
  -> slot ID = physical block ID * block_size + offset
  -> K/V tensors: selected layer/group, physical page, head, and slot layout
  -> attention backend reads cached K/V and writes new K/V
```

For the common case of a full-attention group and no context parallelism,
the GPU slot-mapping kernel implements exactly that formula. The block table
is indexed by the request's worker state index and logical block index;
physical IDs need not be contiguous. The `-1` padding sentinel is not a real
slot and must not write K/V. Context parallelism can remap positions and
send nonlocal tokens to padding; other cache groups can disable ordinary slot
mapping altogether. The model-specific group and backend determine which
rules apply.

On the scheduler side, `KVCacheManager` coordinates KV-cache groups through
single-type managers. Each request has a logical list of `KVCacheBlock`
objects per group; the ID is a physical pool index, not a token position or
byte address. `KVCacheBlocks.get_block_ids()` returns one inner list per
group. `allocate_slots()` accounts for already computed tokens, local prefix
hits, externally computed tokens, and new tokens; for ordinary full attention,
the needed block count is `ceil(total_tokens / block_size)`. A partial tail
is allocated as a whole block. The pool reserves physical ID `0` as a null
placeholder; it is never a normal allocation, and the null reference count
is not maintained. The pool is logical allocation/accounting state in
EngineCore; actual K/V bytes live in worker tensors.

New requests receive their full block-ID list in `NewRequestData`.
Continuing requests receive only newly allocated IDs in
`CachedRequestData.new_block_ids`. In `model_runner.py`, `overwrite=True`
initializes a new request row and `overwrite=False` appends deltas to an
existing one. The worker's `BlockTables` persists per-request rows between
steps; `gather_block_tables()` selects the active rows for the batch. Slot
mappings are computed from batch request indices, token positions and these
tables; `build_slot_mappings_by_layer()` associates group mappings with
layers, and `build_attn_metadata()` passes each group's block table and slot
mapping to backend metadata builders. `init_kv_cache()` allocates worker
cache memory and `bind_kv_caches()` binds per-layer views to attention
layers. The attention backend receives those tensor views and uses the
logical-to-physical mapping for reads/writes.

The exact K/V tensor offset is backend-dependent. `PagedAttention.split_kv_cache()`
illustrates a historical/common layout: key is `[blocks, KV heads, head_size/x,
block_size, x]`, value is `[blocks, KV heads, head_size, block_size]`, where
`x = 16 // element_size`. The `slot_mapping` identifies a flattened physical
page and offset; it is not a byte address, and not every backend has that
layout. `write_to_paged_cache()` delegates to `reshape_and_cache` to write
the key/value at the mapped slots (and it supports scales/dtype options).
Backends can implement their own writes and reads; do not treat this helper
as the attention kernel.

## Milestone: 53 tokens, then token 54

Using block size 16, physical IDs `[7, 2, 19, 11]` and **zero-based**
positions:

| Token (one-based) | Position | Logical block | Offset | Physical ID | Slot |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 0 | 0 | 7 | 112 |
| 16 | 15 | 0 | 15 | 7 | 127 |
| 17 | 16 | 1 | 0 | 2 | 32 |
| 32 | 31 | 1 | 15 | 2 | 47 |
| 33 | 32 | 2 | 0 | 19 | 304 |
| 48 | 47 | 2 | 15 | 19 | 319 |
| 49 | 48 | 3 | 0 | 11 | 176 |
| 53 | 52 | 3 | 4 | 11 | 180 |
| 54 | 53 | 3 | 5 | 11 | 181 |

53 tokens occupy three full blocks plus a five-token tail. Token 54 fits
the existing fourth block; it does not require a new physical ID. Position
64 (token 65) would require logical block 4. In a concrete tensor layout,
token 54 still selects the same physical page/slot for K and V in each
attention layer that shares this block table; their layer views and
head/channel indexing are separate.

## Prefix-cache reuse and eviction

The lab below simulates scheduler-side pool state, not GPU memory. The pool
starts with physical ID `0` reserved and IDs `1..4` free. Hash labels `A`
and `B` stand for distinct, chained full-block identities (not token IDs).

| Event | Result |
| --- | --- |
| A request allocates two blocks and caches `A` and `B` | IDs `1,2`; each refcount 1 |
| The request finishes | Both are still hashed; refcounts 0; free order `[3,4,2,1]` |
| A second request looks up `A,B`, then allocates a third, partial block | `touch()` removes `1,2` from the free queue; each refcount becomes 1; new ID `3` is unhashed |
| The second request finishes | ID `3` is free/unhashed first; cached IDs `2,1` follow in that order: `[3,4,2,1]` |
| Pressure requests three new blocks | Selection order is `3,4,2`; `2` is evicted from the hash map, `1` survives; returned IDs are sorted `[2,3,4]` |
| A lookup for `A,B` | Returns only `A` (ID `1`); the chain stops at the missing `B` |
| Pressure requests one more block | `1` is evicted; `A,B` lookup now returns no hit |

The pool prefers uncached free blocks, then cached candidates in LRU order;
it returns newly selected IDs in ascending order for transfer coalescing
without changing which candidates were evicted. Freeing a request traverses
its blocks tail-first so an older prefix remains preferred over its tail on
ties. A cache hit `touch()` increments refcount even if a block was an
eviction candidate; freeing one request does not reclaim a shared block while
another references it. `evict_blocks()` invalidates a hash, not an active
reference; explicitly evicting an ID does not force-free it or overwrite
live K/V. A partial block is not ordinarily prefix-cacheable in this full
block model; partial-hit/CoW is a separate source feature for supported
fine-grained managers and is not implemented by this toy pool.

For ordinary full attention, the hash for a block includes its parent hash,
current block token IDs and optional extra keys (for example cache salt or
multimodal keys). A later lookup stops at the first missing block; a later
block's hash does not stand alone. The manager caps hits to keep a token for
logits when the entire prompt would otherwise hit, and can round that down
to a block boundary: a complete 16-token prompt can hit 0 rather than 15
under ordinary block alignment. The physical contents are not zeroed by
the pool merely because a hash is removed; scheduler/worker paths handle
new-block zeroing when required and copy-on-write where supported.

## KV bytes

For ordinary separate K and V tensors, approximate bytes per token:

```text
2 × layers × local_KV_heads × head_dimension × bytes_per_KV_dtype
```

For `32` layers, `8` local KV heads, head dimension `128`, and FP16
(`2` bytes), that is `2 × 32 × 8 × 128 × 2 = 131,072` bytes/token
(128 KiB/token). Multiply by token capacity, then round per request to
whole blocks when estimating allocation: with block size 16, a 53-token
request occupies 64 token slots, or 8 MiB for this example. That is logical
KV content, not a total VRAM budget. Use local (per-rank) KV-head counts and
cache dtype, not query heads or model-weight dtype; TP, KV sharing, grouped
or hybrid layers, different K/V dimensions, MLA, quantization, alignment,
and backend layout can change the accounting. `AttentionSpec` computes
`state_content_size_bytes` from head sizes and dtype; `KVCacheSpec` uses
state count and head slots for page size and can include padding. The
formula is a capacity sanity check, not a replacement for actual cache
profiling.

## Lab

The standalone lab needs only Python 3.10+ (no vLLM installation or GPU):

```bash
python3 stage-04-lab/paged_kv_probe.py
python3 -m unittest discover -s stage-04-lab -p 'test_*.py'
```

To inspect additional positions, a different table or a different block size:

```bash
python3 stage-04-lab/paged_kv_probe.py --tokens 65 --positions 0 15 16 52 53 63 64 \
  --physical-blocks 7 2 19 11 6
```

The output reports both the 53-token and 54-token cases, plus the reuse
and eviction snapshots. The helper is intentionally not a replacement for
the vLLM block manager: it models one full-attention group, one allocation
pool, fixed explicit hashes, and no connector, CoW, hybrid retention or
context parallelism.

Inspected source tests:

- `tests/v1/core/test_single_type_kv_cache_manager.py`: `test_get_num_blocks_to_allocate`,
  `test_evictable_cached_blocks_not_double_allocated`, `test_null_block_is_never_pooled`.
- `tests/v1/core/test_prefix_caching.py`: `test_decode`, `test_evict`,
  `test_hash_block_correct_reuse`, `test_computed_blocks_not_evicted`.
- `tests/v1/worker/test_gpu_block_table.py`: `test_block_tables_apply_staged_writes_single_group`,
  `test_slot_mapping_rows_are_aligned`, `test_block_tables_skip_custom_slot_mapping_groups`.
- `tests/v1/worker/cpu/test_cpu_block_table.py`: `test_append_block_ids_updates_cpu_tensors_directly`,
  `test_compute_slot_mappings_cpu`, `test_dummy_request_slot_mapping_is_pad`.

## Milestone checklist

- [x] Read the block manager, pool, worker table and attention layout paths.
- [x] Run the standalone mapping and reuse/eviction lab.
- [ ] Explain the complete translation without looking at the notes.
- [ ] Optional: run the focused upstream tests in an environment with the
  source checkout's dependencies and a matching CPU/GPU platform.

## Check yourself

1. Why can a request's block IDs be noncontiguous without breaking attention?
2. Why must a cached block be touched before a new allocation can evict it?
3. Why does freeing a request not imply its cached prefix is immediately gone?
4. Why does a slot ID not directly identify a byte offset in a K/V tensor?
5. Why is `PagedAttention` not itself the scheduler or the attention kernel?
