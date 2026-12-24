"""Permission- and version-scoped in-memory LRU+TTL cache.

Note: Cache state and invalidation are strictly process-local. Multi-process
or multi-replica deployments (and standalone CLI runs such as
`python -m scripts.init_knowledge`) cannot clear another process's in-memory
cache; rely on `.milvus_initialized` fingerprint changes or a shared cache
(e.g., Redis) for cross-process consistency.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from app.core.observability import metrics


@dataclass
class _CacheEntry:
    value: Any
    expires_at: float
    version: str
    scope: str


def _canonicalize_value(value: Any) -> Any:
    """Produce a deterministic, type-tagged JSON-serializable structure."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            return {"__type__": "float", "value": str(value)}
        return {"__type__": type(value).__name__, "value": value}
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return {"__type__": "list", "items": [_canonicalize_value(v) for v in value]}
    if isinstance(value, tuple):
        return {"__type__": "tuple", "items": [_canonicalize_value(v) for v in value]}
    if isinstance(value, (set, frozenset)):
        encoded_items = [_canonicalize_value(v) for v in value]
        encoded_items.sort(
            key=lambda item: json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        )
        return {"__type__": type(value).__name__, "items": encoded_items}
    if isinstance(value, dict):
        pairs = [
            [_canonicalize_value(k), _canonicalize_value(v)]
            for k, v in value.items()
        ]
        pairs.sort(
            key=lambda pair: json.dumps(pair[0], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        )
        return {"__type__": "dict", "items": pairs}
    return {
        "__type__": f"{type(value).__module__}.{type(value).__qualname__}",
        "repr": repr(value),
    }


def _safe_positive_int(env_name: str, default: int) -> int:
    raw = os.getenv(env_name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(1, int(raw.strip()))
    except ValueError:
        return default


def _safe_positive_float(env_name: str, default: float) -> float:
    raw = os.getenv(env_name)
    if raw is None or not raw.strip():
        return default
    try:
        parsed = float(raw.strip())
    except ValueError:
        return default
    if not math.isfinite(parsed) or parsed <= 0:
        return default
    return max(1.0, parsed)


class ScopedTTLLRUCache:
    """Thread-safe LRU cache with TTL expiration, scope/user isolation, and version keys."""

    def __init__(
        self,
        *,
        name: str = "rag",
        max_size: int = 256,
        ttl_seconds: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_size < 1:
            raise ValueError("max_size must be >= 1")
        if not math.isfinite(ttl_seconds) or ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be finite and positive")
        self.name = name
        self.max_size = int(max_size)
        self.ttl_seconds = float(ttl_seconds)
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, _CacheEntry] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._expired = 0
        self._evictions = 0
        self._invalidations = 0

    @staticmethod
    def build_key(
        query: str,
        *,
        scope: str,
        version: str,
        user_id: str | None = None,
        filters: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> str:
        """Build an opaque digest key bound to scope, identity, version, and filters."""
        normalized_query = " ".join(str(query).split()).casefold()
        # Preserve None vs literal string "anonymous" so they cannot collide.
        identity = None if user_id is None else str(user_id)
        payload = {
            "scope": str(scope),
            "user_id": identity,
            "version": str(version),
            "query": normalized_query,
            "filters": _canonicalize_value(filters or {}),
            "extra": _canonicalize_value(extra or {}),
        }
        canonical = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _update_entry_gauge_locked(self) -> None:
        metrics.set_gauge("cache_entries", float(len(self._entries)), cache=self.name)

    def get(self, key: str) -> tuple[bool, Any]:
        with self._lock:
            now = self._clock()
            entry = self._entries.get(key)
            if entry is None:
                self._misses += 1
                metrics.inc("cache_requests_total", cache=self.name, result="miss")
                return False, None
            if entry.expires_at <= now:
                self._entries.pop(key, None)
                self._expired += 1
                self._misses += 1
                metrics.inc("cache_requests_total", cache=self.name, result="expired")
                self._update_entry_gauge_locked()
                return False, None
            self._entries.move_to_end(key)
            self._hits += 1
            raw_value = entry.value
            metrics.inc("cache_requests_total", cache=self.name, result="hit")
        return True, copy.deepcopy(raw_value)

    def set(
        self,
        key: str,
        value: Any,
        *,
        version: str = "default",
        scope: str = "default",
        ttl_seconds: float | None = None,
    ) -> None:
        ttl = self.ttl_seconds if ttl_seconds is None else float(ttl_seconds)
        if not math.isfinite(ttl) or ttl <= 0:
            return
        # Deep-copy outside the lock so failures cannot corrupt LRU order or block readers.
        copied_value = copy.deepcopy(value)
        with self._lock:
            now = self._clock()
            if key in self._entries:
                self._entries.move_to_end(key)
            self._entries[key] = _CacheEntry(
                value=copied_value,
                expires_at=now + ttl,
                version=str(version),
                scope=str(scope),
            )
            while len(self._entries) > self.max_size:
                self._entries.popitem(last=False)
                self._evictions += 1
                metrics.inc("cache_evictions_total", cache=self.name)
            self._update_entry_gauge_locked()

    def invalidate(
        self,
        *,
        version: str | None = None,
        scope: str | None = None,
    ) -> int:
        with self._lock:
            if version is None and scope is None:
                removed = len(self._entries)
                self._entries.clear()
            else:
                targets = [
                    key
                    for key, entry in self._entries.items()
                    if (version is None or entry.version == str(version))
                    and (scope is None or entry.scope == str(scope))
                ]
                for key in targets:
                    self._entries.pop(key, None)
                removed = len(targets)
            self._invalidations += removed
            if removed:
                metrics.inc("cache_invalidations_total", value=removed, cache=self.name)
            self._update_entry_gauge_locked()
            return removed

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "entries": len(self._entries),
                "hits": self._hits,
                "misses": self._misses,
                "expired": self._expired,
                "evictions": self._evictions,
                "invalidations": self._invalidations,
            }


_version_lock = threading.Lock()
_cached_marker_sig: tuple[str, int, int, int] | None = None
_cached_kb_version: str | None = None


def _default_marker_path() -> Path | None:
    try:
        from app.core.paths import MILVUS_INIT_MARKER
        return MILVUS_INIT_MARKER
    except Exception:
        return None


def get_kb_version(marker_path: Path | None = None) -> str:
    """Read the initialized knowledge corpus fingerprint as cache version key."""
    global _cached_marker_sig, _cached_kb_version
    override = os.getenv("KB_VERSION", "").strip()
    if override:
        return override
    default_marker = _default_marker_path()
    target_path = default_marker if marker_path is None else marker_path
    if target_path is None:
        return "unknown"

    is_default = default_marker is not None and target_path == default_marker
    with _version_lock:
        try:
            fd = os.open(str(target_path), os.O_RDONLY)
        except OSError:
            if is_default:
                _cached_marker_sig = None
                _cached_kb_version = None
            return "uninitialized"
        try:
            st = os.fstat(fd)
            sig = (str(target_path), st.st_mtime_ns, st.st_size, st.st_ino)
            if is_default and _cached_marker_sig == sig and _cached_kb_version is not None:
                return _cached_kb_version
            with os.fdopen(fd, "r", encoding="utf-8") as handle:
                fd = -1  # Ownership transferred to file object.
                payload = json.load(handle)
            fingerprint = payload.get("fingerprint") if isinstance(payload, dict) else None
            stripped = str(fingerprint).strip() if fingerprint is not None else ""
            version = stripped if stripped else "unknown"
        except (OSError, ValueError):
            if is_default:
                _cached_marker_sig = None
                _cached_kb_version = None
            return "unknown"
        finally:
            if fd != -1:
                os.close(fd)

        if is_default:
            if version != "unknown":
                _cached_marker_sig = sig
                _cached_kb_version = version
            else:
                # Never pin an invalid/empty marker as cached version.
                _cached_marker_sig = None
                _cached_kb_version = None
        return version


rag_cache = ScopedTTLLRUCache(
    name="rag",
    max_size=_safe_positive_int("RAG_CACHE_MAX_SIZE", 256),
    ttl_seconds=_safe_positive_float("RAG_CACHE_TTL_SECONDS", 300.0),
)


def invalidate_rag_cache(*, version: str | None = None, scope: str | None = None) -> int:
    """Clear process-local RAG cache entries (and marker version cache)."""
    global _cached_marker_sig, _cached_kb_version
    with _version_lock:
        _cached_marker_sig = None
        _cached_kb_version = None
    return rag_cache.invalidate(version=version, scope=scope)
