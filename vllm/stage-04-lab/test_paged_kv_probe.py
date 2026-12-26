import unittest

from paged_kv_probe import BlockPool, default_positions, kv_bytes, map_token, simulate_reuse


class PagedKVProbeTests(unittest.TestCase):
    def test_default_mapping_including_token_54(self):
        physical = [7, 2, 19, 11]
        expected = {
            0: (0, 0, 7, 112),
            15: (0, 15, 7, 127),
            16: (1, 0, 2, 32),
            47: (2, 15, 19, 319),
            52: (3, 4, 11, 180),
            53: (3, 5, 11, 181),
        }
        for position, (logical, offset, physical_id, slot) in expected.items():
            with self.subTest(position=position):
                self.assertEqual(map_token(position, physical, 16), {
                    "token": position + 1, "position": position,
                    "logical_block": logical, "offset": offset,
                    "physical_id": physical_id, "slot": slot,
                })
        self.assertEqual(map_token(64, physical + [6], 16)["slot"], 96)

    def test_invalid_mapping(self):
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            map_token(-1, [7], 16)
        with self.assertRaisesRegex(ValueError, "positive"):
            map_token(0, [7], 0)
        with self.assertRaisesRegex(ValueError, "reserved"):
            map_token(0, [0], 16)
        with self.assertRaisesRegex(ValueError, "unique"):
            map_token(0, [7, 7], 16)
        with self.assertRaisesRegex(ValueError, "no physical block"):
            map_token(16, [7], 16)

    def test_default_positions_follow_boundaries_and_last_tokens(self):
        self.assertEqual(default_positions(54, 16), [0, 15, 16, 31, 32, 47, 48, 52, 53])
        self.assertEqual(default_positions(3, 8), [0, 1, 2])
        self.assertEqual(default_positions(9, 8), [0, 7, 8])

    def test_reuse_and_eviction(self):
        events = simulate_reuse()
        self.assertEqual(events["a_finishes"]["free_order"], [3, 4, 2, 1])
        b = events["b_hits_and_allocates_partial_tail"]
        self.assertEqual((b["hits"], b["tail"]), ([1, 2], [3]))
        self.assertEqual(b["blocks"]["1"], {"ref_cnt": 1, "key": "A"})
        self.assertEqual(b["blocks"]["2"], {"ref_cnt": 1, "key": "B"})
        self.assertEqual(b["blocks"]["3"], {"ref_cnt": 1, "key": None})
        self.assertEqual(events["b_finishes"]["free_order"], [3, 4, 2, 1])
        pressure = events["pressure_three_blocks"]
        self.assertEqual((pressure["allocated"], pressure["evicted"]), ([2, 3, 4], [2]))
        self.assertEqual(events["lookup_after_partial_eviction"]["hits"], [1])
        self.assertEqual(events["pressure_one_more"]["evicted"], [1])
        self.assertEqual(events["lookup_after_full_eviction"]["hits"], [])

    def test_shared_reference_prevents_eviction_and_explicit_eviction_keeps_owner(self):
        pool = BlockPool(3)
        original, _ = pool.allocate(1)
        pool.cache(original, ["A"])
        self.assertEqual(pool.lookup(["A"]), [1])
        pool.touch([1])
        pool.free_blocks(original)
        self.assertEqual(pool.free, [2])
        self.assertEqual(pool.blocks[1].ref_cnt, 1)
        pool.evict([1])
        self.assertEqual(pool.lookup(["A"]), [])
        self.assertEqual(pool.blocks[1].ref_cnt, 1)
        pool.free_blocks([1])
        self.assertEqual(pool.free, [1, 2])

    def test_pool_invalidates_only_full_hashes_and_looks_up_prefix(self):
        pool = BlockPool(4)
        ids, _ = pool.allocate(3)
        pool.cache(ids[:2], ["A", "B"])
        self.assertEqual(pool.lookup(["A", "B", "C"]), [1, 2])
        pool.evict([1])
        self.assertEqual(pool.lookup(["A", "B"]), [])
        self.assertEqual(pool.blocks[2].key, "B")
        self.assertIsNone(pool.blocks[3].key)
        with self.assertRaisesRegex(ValueError, "cannot allocate"):
            pool.allocate(1)

    def test_disabled_caching_does_not_retain_hashes(self):
        pool = BlockPool(3, enable_caching=False)
        ids, _ = pool.allocate(1)
        pool.cache(ids, ["A"])
        pool.free_blocks(ids)
        self.assertEqual(pool.lookup(["A"]), [])
        self.assertEqual(pool.free, [1, 2])

    def test_kv_bytes(self):
        self.assertEqual(kv_bytes(32, 8, 128, 2), 131072)
        with self.assertRaisesRegex(ValueError, "positive"):
            kv_bytes(32, 0, 128, 2)


if __name__ == "__main__":
    unittest.main()
