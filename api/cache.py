"""Bounded per-process TTL response cache (non-persistent, single-worker only)."""
from __future__ import annotations
from collections import OrderedDict
from copy import deepcopy
from hashlib import sha256
import json
from threading import Lock
from time import monotonic


class TTLCache:
    def __init__(self, ttl: int = 60, max_entries: int = 512):
        self.ttl = max(0, ttl)
        self.max_entries = max(0, max_entries)
        self._values: OrderedDict[str, tuple[float, dict]] = OrderedDict()
        self._lock = Lock()

    @staticmethod
    def key(namespace: str, payload: dict) -> str:
        raw = json.dumps([namespace, payload], sort_keys=True, separators=(",", ":"), default=str)
        return sha256(raw.encode()).hexdigest()

    def get(self, key: str) -> dict | None:
        with self._lock:
            item = self._values.get(key)
            if item is None:
                return None
            deadline, data = item
            if monotonic() >= deadline:
                del self._values[key]
                return None
            self._values.move_to_end(key)
            return deepcopy(data)

    def put(self, key: str, value: dict) -> None:
        if not self.ttl or not self.max_entries:
            return
        with self._lock:
            self._values[key] = (monotonic() + self.ttl, deepcopy(value))
            self._values.move_to_end(key)
            while len(self._values) > self.max_entries:
                self._values.popitem(last=False)
