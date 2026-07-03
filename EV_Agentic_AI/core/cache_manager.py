"""Small TTL cache for FAST-SAR agent results."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any


@dataclass
class CacheEntry:
    value: Any
    created_at: datetime
    ttl_seconds: int

    def fresh(self) -> bool:
        return datetime.now() - self.created_at <= timedelta(seconds=self.ttl_seconds)


class CacheManager:
    def __init__(self) -> None:
        self._entries: dict[str, CacheEntry] = {}
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Any | None:
        entry = self._entries.get(key)
        if entry and entry.fresh():
            self.hits += 1
            return entry.value
        if entry:
            self._entries.pop(key, None)
        self.misses += 1
        return None

    def set(self, key: str, value: Any, ttl_seconds: int) -> None:
        self._entries[key] = CacheEntry(value, datetime.now(), ttl_seconds)

    def stats(self) -> dict[str, int]:
        return {"hits": self.hits, "misses": self.misses, "entries": len(self._entries)}
