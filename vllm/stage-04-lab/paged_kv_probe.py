"""Model a full-attention block table and prefix-cache reuse without vLLM."""

import argparse
import json
from dataclasses import dataclass


def map_token(position: int, physical_blocks: list[int], block_size: int) -> dict:
    if block_size < 1:
        raise ValueError("block size must be positive")
    if position < 0:
        raise ValueError("token position must be nonnegative (zero-based)")
    if any(block_id < 1 for block_id in physical_blocks):
        raise ValueError("physical IDs must be positive (0 is reserved)")
    if len(physical_blocks) != len(set(physical_blocks)):
        raise ValueError("physical IDs must be unique")
    logical_block, offset = divmod(position, block_size)
    if logical_block >= len(physical_blocks):
        raise ValueError(f"no physical block for logical block {logical_block}")
    physical_id = physical_blocks[logical_block]
    return {
        "token": position + 1,
        "position": position,
        "logical_block": logical_block,
        "offset": offset,
        "physical_id": physical_id,
        "slot": physical_id * block_size + offset,
    }


def kv_bytes(
    layers: int, local_kv_heads: int, head_dimension: int, bytes_per_kv_dtype: int
) -> int:
    if min(layers, local_kv_heads, head_dimension, bytes_per_kv_dtype) < 1:
        raise ValueError("KV dimensions and dtype size must be positive")
    return 2 * layers * local_kv_heads * head_dimension * bytes_per_kv_dtype


@dataclass
class Block:
    block_id: int
    ref_cnt: int = 0
    key: str | None = None


class BlockPool:
    """A one-group toy pool; explicit keys stand in for full-block hashes."""

    def __init__(self, num_blocks: int, enable_caching: bool = True):
        if num_blocks < 2:
            raise ValueError("pool must include reserved ID 0 and a usable block")
        self.enable_caching = enable_caching
        self.blocks = {i: Block(i) for i in range(num_blocks)}
        self.free = list(range(1, num_blocks))

    def allocate(self, count: int) -> tuple[list[int], list[int]]:
        if not 0 <= count <= len(self.free):
            raise ValueError(f"cannot allocate {count} blocks: {len(self.free)} free")
        selected = self.free[:count]
        del self.free[:count]
        evicted = []
        for block_id in selected:
            block = self.blocks[block_id]
            if block.key is not None:
                evicted.append(block_id)
                block.key = None
            block.ref_cnt = 1
        return sorted(selected), evicted

    def cache(self, block_ids: list[int], keys: list[str]) -> None:
        if len(block_ids) != len(keys) or len(keys) != len(set(keys)):
            raise ValueError("provide one distinct key per block")
        if not self.enable_caching:
            return
        for block_id, key in zip(block_ids, keys):
            block = self.blocks[block_id]
            if block_id == 0 or block.ref_cnt != 1 or block.key is not None:
                raise ValueError(f"block {block_id} is not exclusively writable")
            if any(other.key == key for other in self.blocks.values()):
                raise ValueError(f"key already cached: {key}")
            block.key = key

    def lookup(self, keys: list[str]) -> list[int]:
        if not self.enable_caching:
            return []
        hits = []
        for key in keys:
            block = next((b for b in self.blocks.values() if b.key == key), None)
            if block is None:
                break
            hits.append(block.block_id)
        return hits

    def touch(self, block_ids: list[int]) -> None:
        for block_id in block_ids:
            block = self.blocks[block_id]
            if block_id == 0 or block.key is None:
                raise ValueError(f"block {block_id} is not cached")
            if block.ref_cnt == 0:
                self.free.remove(block_id)
            block.ref_cnt += 1

    def free_blocks(self, block_ids: list[int]) -> None:
        for block_id in block_ids:
            block = self.blocks[block_id]
            if block_id == 0 or block.ref_cnt == 0:
                raise ValueError(f"block {block_id} has no reference to free")
            block.ref_cnt -= 1
            if block.ref_cnt == 0:
                if block.key is None:
                    self.free.insert(0, block_id)
                else:
                    self.free.append(block_id)

    def evict(self, block_ids: list[int]) -> None:
        for block_id in block_ids:
            if block_id == 0:
                raise ValueError("null block cannot be evicted")
            self.blocks[block_id].key = None

    def snapshot(self) -> dict:
        return {
            "free_order": self.free.copy(),
            "blocks": {
                str(block_id): {"ref_cnt": block.ref_cnt, "key": block.key}
                for block_id, block in self.blocks.items() if block_id
            },
        }


def simulate_reuse() -> dict:
    pool = BlockPool(5)
    events = {}
    a, _ = pool.allocate(2)
    pool.cache(a, ["A", "B"])
    events["a_allocates_and_caches"] = pool.snapshot()

    pool.free_blocks(list(reversed(a)))
    events["a_finishes"] = pool.snapshot()

    hits = pool.lookup(["A", "B"])
    pool.touch(hits)
    tail, _ = pool.allocate(1)
    events["b_hits_and_allocates_partial_tail"] = {
        "hits": hits, "tail": tail, **pool.snapshot()
    }

    pool.free_blocks(list(reversed(hits + tail)))
    events["b_finishes"] = pool.snapshot()

    pressure, evicted = pool.allocate(3)
    events["pressure_three_blocks"] = {
        "allocated": pressure, "evicted": evicted, **pool.snapshot()
    }

    hits = pool.lookup(["A", "B", "C"])
    events["lookup_after_partial_eviction"] = {"hits": hits, **pool.snapshot()}

    pressure, evicted = pool.allocate(1)
    events["pressure_one_more"] = {
        "allocated": pressure, "evicted": evicted, **pool.snapshot()
    }
    events["lookup_after_full_eviction"] = {
        "hits": pool.lookup(["A", "B"]), **pool.snapshot()
    }
    return events


def positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def default_positions(tokens: int, block_size: int) -> list[int]:
    positions = set()
    for position in range(0, tokens, block_size):
        positions.add(position)
        positions.add(min(position + block_size - 1, tokens - 1))
    positions.update(range(max(0, tokens - 2), tokens))
    return sorted(positions)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block-size", type=positive, default=16)
    parser.add_argument("--tokens", type=positive, default=54)
    parser.add_argument(
        "--physical-blocks", type=positive, nargs="+", default=[7, 2, 19, 11]
    )
    parser.add_argument("--positions", type=int, nargs="+")
    args = parser.parse_args()
    if (args.tokens + args.block_size - 1) // args.block_size > len(args.physical_blocks):
        parser.error("--tokens requires more blocks than --physical-blocks provides")
    positions = args.positions
    if positions is None:
        positions = default_positions(args.tokens, args.block_size)
    try:
        positions = [map_token(p, args.physical_blocks, args.block_size)
                     for p in positions]
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps({
        "block_size": args.block_size,
        "physical_blocks": args.physical_blocks,
        "required_blocks": (args.tokens + args.block_size - 1) // args.block_size,
        "positions": positions,
        "kv_bytes_per_token_example": {
            "layers": 32, "local_kv_heads": 8, "head_dimension": 128,
            "bytes_per_kv_dtype": 2, "bytes": kv_bytes(32, 8, 128, 2),
        },
        "reuse_and_eviction": simulate_reuse(),
    }, indent=2))


if __name__ == "__main__":
    main()
