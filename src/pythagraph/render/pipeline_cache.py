"""LRU cache of GPU pipelines and of refused shader sources (phase 12b).

Pipelines are keyed by the WGSL text **and** the target format: the PNG
export may render into a different format than the screen.  At most
``MAX_ENTRIES`` pipelines are kept; the least recently used are dropped.

Refused sources are remembered on their own (format-independent), so a
shader the driver rejects is never compiled again, not even once per
frame.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

MAX_PIPELINES = 128

# (shader text, target format) -> (pipeline, bind group layout)
CacheKey = tuple[str, str]


class PipelineCache:
    """Small LRU store; creation itself happens in the caller."""

    def __init__(self) -> None:
        self._pipelines: OrderedDict[CacheKey, Any] = OrderedDict()
        self._rejected: set[str] = set()

    def get(self, key: CacheKey) -> Any | None:
        """Cached bundle for ``key``, refreshed as most recently used."""
        bundle = self._pipelines.pop(key, None)
        if bundle is not None:
            self._pipelines[key] = bundle
        return bundle

    def put(self, key: CacheKey, bundle: Any) -> None:
        """Store a bundle, evicting the least recently used if full."""
        self._pipelines[key] = bundle
        while len(self._pipelines) > MAX_PIPELINES:
            self._pipelines.popitem(last=False)

    def rejected(self, source: str) -> bool:
        """True when ``source`` already failed on this device."""
        return source in self._rejected

    def reject(self, source: str) -> None:
        """Remember ``source`` as refused by the driver."""
        self._rejected.add(source)

    def clear(self) -> None:
        self._pipelines.clear()
        self._rejected.clear()