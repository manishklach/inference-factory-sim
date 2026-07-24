from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CacheLookup:
    tier: str | None
    tokens: int
    restore_seconds: float


@dataclass(slots=True)
class CacheEntry:
    key: str
    tokens: int
    size_bytes: int


class TieredKVCache:
    """Exclusive HBM/DRAM/NVMe LRU hierarchy for reusable prefix KV blocks."""

    def __init__(
        self,
        capacities_bytes: dict[str, int],
        bandwidth_bytes_s: dict[str, float],
        latencies_s: dict[str, float] | None = None,
    ) -> None:
        self.capacities = capacities_bytes
        self.bandwidth = bandwidth_bytes_s
        self.latencies = latencies_s or {
            "hbm": 0.000_002,
            "dram": 0.000_020,
            "nvme": 0.000_120,
        }
        self.levels: dict[str, OrderedDict[str, CacheEntry]] = {
            tier: OrderedDict() for tier in ("hbm", "dram", "nvme")
        }
        self.used = {tier: 0 for tier in self.levels}

    def lookup(self, key: str | None) -> CacheLookup:
        if key is None:
            return CacheLookup(None, 0, 0.0)
        for tier in ("hbm", "dram", "nvme"):
            entry = self.levels[tier].get(key)
            if entry is None:
                continue
            self.levels[tier].move_to_end(key)
            seconds = self.latencies[tier] + entry.size_bytes / self.bandwidth[tier]
            if tier != "hbm":
                self._remove(tier, key)
                self._insert("hbm", entry)
            return CacheLookup(tier, entry.tokens, seconds)
        return CacheLookup(None, 0, 0.0)

    def put(self, key: str | None, tokens: int, bytes_per_token: int) -> None:
        if key is None or tokens <= 0:
            return
        self.remove(key)
        entry = CacheEntry(key, tokens, tokens * bytes_per_token)
        self._insert("hbm", entry)

    def remove(self, key: str) -> None:
        for tier in self.levels:
            if key in self.levels[tier]:
                self._remove(tier, key)

    def _remove(self, tier: str, key: str) -> CacheEntry:
        entry = self.levels[tier].pop(key)
        self.used[tier] -= entry.size_bytes
        return entry

    def _insert(self, tier: str, entry: CacheEntry) -> None:
        order = ("hbm", "dram", "nvme")
        tier_index = order.index(tier)
        if entry.size_bytes > self.capacities[tier]:
            if tier_index + 1 < len(order):
                self._insert(order[tier_index + 1], entry)
            return
        self.levels[tier][entry.key] = entry
        self.used[tier] += entry.size_bytes
        while self.used[tier] > self.capacities[tier]:
            _, evicted = self.levels[tier].popitem(last=False)
            self.used[tier] -= evicted.size_bytes
            if tier_index + 1 < len(order):
                self._insert(order[tier_index + 1], evicted)

    def snapshot(self) -> dict[str, dict[str, int]]:
        return {
            tier: {"entries": len(entries), "bytes": self.used[tier]}
            for tier, entries in self.levels.items()
        }

