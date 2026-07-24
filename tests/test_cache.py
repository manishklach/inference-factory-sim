import unittest

from inference_factory.cache import TieredKVCache


class TieredKVCacheTests(unittest.TestCase):
    def make_cache(self) -> TieredKVCache:
        return TieredKVCache(
            capacities_bytes={"hbm": 100, "dram": 200, "nvme": 1_000},
            bandwidth_bytes_s={"hbm": 1_000, "dram": 500, "nvme": 100},
            latencies_s={"hbm": 0, "dram": 0, "nvme": 0},
        )

    def test_eviction_flows_to_lower_tier_and_promotes_on_hit(self) -> None:
        cache = self.make_cache()
        cache.put("a", tokens=10, bytes_per_token=10)
        cache.put("b", tokens=10, bytes_per_token=10)
        self.assertEqual(cache.lookup("a").tier, "dram")
        self.assertEqual(cache.lookup("a").tokens, 10)
        self.assertEqual(cache.lookup("missing").tokens, 0)

    def test_oversized_entry_falls_through_to_nvme(self) -> None:
        cache = self.make_cache()
        cache.put("large", tokens=50, bytes_per_token=10)
        self.assertEqual(cache.lookup("large").tier, "nvme")


if __name__ == "__main__":
    unittest.main()

