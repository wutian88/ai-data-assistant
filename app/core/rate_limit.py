"""Thread- and async-safe rate limiting and concurrency guards."""

from __future__ import annotations

import hashlib
import math
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import Callable

from app.core.observability import metrics


def hash_client_id(raw_key: str) -> str:
    """Hash API keys before storing them in in-memory limiter structures."""
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class RateLimitDecision:
    allowed: bool
    retry_after: int = 0
    remaining: float = 0.0


class TokenBucketLimiter:
    """Bounded in-memory token bucket limiter with LRU eviction and idle cleanup."""

    def __init__(
        self,
        *,
        rate_per_second: float,
        capacity: float,
        max_keys: int = 4096,
        idle_ttl_seconds: float = 600.0,
        enabled: bool = True,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not math.isfinite(rate_per_second) or rate_per_second <= 0:
            raise ValueError("rate_per_second must be finite and positive")
        if not math.isfinite(capacity) or capacity <= 0:
            raise ValueError("capacity must be finite and positive")
        if max_keys < 1:
            raise ValueError("max_keys must be >= 1")
        if not math.isfinite(idle_ttl_seconds) or idle_ttl_seconds < 0:
            raise ValueError("idle_ttl_seconds must be finite and non-negative")
        self.rate_per_second = float(rate_per_second)
        self.capacity = float(capacity)
        self.max_keys = int(max_keys)
        self.idle_ttl_seconds = float(idle_ttl_seconds)
        self.enabled = bool(enabled)
        self._clock = clock
        self._lock = threading.Lock()
        # Maps client_id -> (tokens, last_refill_timestamp), ordered oldest-touch first.
        self._buckets: OrderedDict[str, tuple[float, float]] = OrderedDict()

    def configure(
        self,
        *,
        rate_per_second: float | None = None,
        capacity: float | None = None,
        enabled: bool | None = None,
    ) -> None:
        """Atomically update limiter parameters under the internal lock."""
        with self._lock:
            if rate_per_second is not None:
                if not math.isfinite(rate_per_second) or rate_per_second <= 0:
                    raise ValueError("rate_per_second must be finite and positive")
                self.rate_per_second = float(rate_per_second)
            if capacity is not None:
                if not math.isfinite(capacity) or capacity <= 0:
                    raise ValueError("capacity must be finite and positive")
                self.capacity = float(capacity)
            if enabled is not None:
                self.enabled = bool(enabled)

    def _evict_locked(self, now: float, *, max_len: int | None = None) -> None:
        if self.idle_ttl_seconds > 0:
            cutoff = now - self.idle_ttl_seconds
            # OrderedDict stays sorted by last_ts because `now` is read inside `_lock`.
            while self._buckets:
                oldest_key, (_, oldest_ts) = next(iter(self._buckets.items()))
                if oldest_ts <= cutoff:
                    self._buckets.pop(oldest_key, None)
                else:
                    break
        target = self.max_keys if max_len is None else max(0, max_len)
        while len(self._buckets) > target:
            self._buckets.popitem(last=False)

    def consume(self, client_id: str, tokens: float = 1.0) -> RateLimitDecision:
        if not math.isfinite(tokens) or tokens <= 0:
            raise ValueError("tokens must be finite and positive")

        outcome = "allowed"
        decision: RateLimitDecision
        with self._lock:
            if not self.enabled:
                outcome = "disabled"
                decision = RateLimitDecision(allowed=True, retry_after=0, remaining=self.capacity)
            elif tokens > self.capacity:
                # Impossible request: reject without promising a misleading short retry_after.
                outcome = "rejected"
                decision = RateLimitDecision(allowed=False, retry_after=0, remaining=0.0)
            else:
                now = self._clock()
                self._evict_locked(now)
                is_new = client_id not in self._buckets
                if is_new and len(self._buckets) >= self.max_keys:
                    self._evict_locked(now, max_len=self.max_keys - 1)
                current_tokens, last_ts = self._buckets.get(client_id, (self.capacity, now))
                elapsed = max(0.0, now - last_ts)
                refilled = min(self.capacity, current_tokens + elapsed * self.rate_per_second)
                if refilled >= tokens:
                    remaining = refilled - tokens
                    self._buckets[client_id] = (remaining, now)
                    self._buckets.move_to_end(client_id)
                    outcome = "allowed"
                    decision = RateLimitDecision(allowed=True, retry_after=0, remaining=remaining)
                else:
                    self._buckets[client_id] = (refilled, now)
                    self._buckets.move_to_end(client_id)
                    deficit = tokens - refilled
                    retry_after = max(1, math.ceil(deficit / self.rate_per_second))
                    outcome = "rejected"
                    decision = RateLimitDecision(allowed=False, retry_after=retry_after, remaining=refilled)

        metrics.inc("rate_limit_requests_total", limiter="token_bucket", outcome=outcome)
        return decision

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()

    def bucket_count(self) -> int:
        with self._lock:
            return len(self._buckets)


def prune_sliding_window_buckets(
    buckets: dict[str, deque[float]],
    *,
    now: float,
    window_seconds: float,
    max_keys: int | None = 4096,
) -> int:
    """Drop expired timestamps and stale/excess client keys from sliding windows."""
    if window_seconds <= 0:
        removed = len(buckets)
        buckets.clear()
        return removed
    cutoff = now - window_seconds
    removed = 0
    for key in list(buckets.keys()):
        bucket = buckets[key]
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if not bucket:
            buckets.pop(key, None)
            removed += 1
    if max_keys is not None and max_keys >= 0 and len(buckets) > max_keys:
        # Evict keys with oldest most-recent timestamp first.
        overflow = len(buckets) - max_keys
        ordered = sorted(buckets.items(), key=lambda item: item[1][-1] if item[1] else 0.0)
        for key, _ in ordered[:overflow]:
            buckets.pop(key, None)
            removed += 1
    return removed


def check_sliding_window(
    buckets: dict[str, deque[float]],
    *,
    client_id: str,
    now: float,
    max_requests: int,
    window_seconds: float,
    max_keys: int | None = 4096,
) -> RateLimitDecision:
    """Bounded sliding-window check (caller must synchronize concurrent access)."""
    if max_requests <= 0:
        safe_window = window_seconds if math.isfinite(window_seconds) and window_seconds > 0 else 1.0
        metrics.inc("rate_limit_requests_total", limiter="sliding_window", outcome="rejected")
        return RateLimitDecision(
            allowed=False,
            retry_after=max(1, math.ceil(max(1.0, safe_window))),
            remaining=0.0,
        )
    if window_seconds <= 0:
        metrics.inc("rate_limit_requests_total", limiter="sliding_window", outcome="allowed")
        return RateLimitDecision(allowed=True, retry_after=0, remaining=float(max_requests))

    target_before_insert = (
        max(0, max_keys - 1) if (max_keys is not None and max_keys > 0 and client_id not in buckets) else max_keys
    )
    prune_sliding_window_buckets(
        buckets,
        now=now,
        window_seconds=window_seconds,
        max_keys=target_before_insert,
    )
    bucket = buckets.setdefault(client_id, deque())
    cutoff = now - window_seconds
    while bucket and bucket[0] <= cutoff:
        bucket.popleft()

    if len(bucket) >= max_requests:
        retry_after = max(1, math.ceil(window_seconds - (now - bucket[0])))
        metrics.inc("rate_limit_requests_total", limiter="sliding_window", outcome="rejected")
        return RateLimitDecision(allowed=False, retry_after=retry_after, remaining=0.0)

    bucket.append(now)
    metrics.inc("rate_limit_requests_total", limiter="sliding_window", outcome="allowed")
    return RateLimitDecision(
        allowed=True,
        retry_after=0,
        remaining=float(max(0, max_requests - len(bucket))),
    )
