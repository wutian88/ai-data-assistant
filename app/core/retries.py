"""Bounded provider retries with retry budget, deadline check, jitter, and usage tracking."""

from __future__ import annotations

import asyncio
import contextvars
import logging
import math
import os
import random
import threading
import time
from collections import deque
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from datetime import datetime, timezone
from typing import Any, Callable

from app.core.observability import metrics

logger = logging.getLogger(__name__)


RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
_RETRYABLE_ERROR_NAMES = frozenset({
    "APIConnectionError",
    "APITimeoutError",
    "TimeoutException",
    "ConnectError",
    "ReadError",
    "WriteError",
    "RemoteProtocolError",
    "PoolTimeout",
})


def _safe_float_env(name: str, default: float, *, minimum: float = 0.0, allow_zero: bool = True) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = float(raw.strip())
    except ValueError:
        return default
    if not math.isfinite(val):
        return default
    if allow_zero:
        return max(minimum, val)
    return val if val > minimum else default


def _safe_nonneg_int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(0, int(raw.strip()))
    except ValueError:
        return default


class RetryBudget:
    """Thread-safe sliding-window retry budget to prevent retry storms."""

    def __init__(
        self,
        *,
        window_seconds: float = 60.0,
        max_ratio: float = 0.2,
        min_retries_per_window: int = 2,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not math.isfinite(window_seconds) or window_seconds <= 0:
            raise ValueError("window_seconds must be finite and positive")
        if not math.isfinite(max_ratio) or max_ratio < 0:
            raise ValueError("max_ratio must be finite and non-negative")
        if min_retries_per_window < 0:
            raise ValueError("min_retries_per_window must be non-negative")
        self.window_seconds = float(window_seconds)
        self.max_ratio = float(max_ratio)
        self.min_retries_per_window = int(min_retries_per_window)
        self._clock = clock
        self._lock = threading.Lock()
        self._calls: deque[float] = deque()
        self._retries: deque[float] = deque()

    def _prune_locked(self, now: float) -> None:
        cutoff = now - self.window_seconds
        while self._calls and self._calls[0] <= cutoff:
            self._calls.popleft()
        while self._retries and self._retries[0] <= cutoff:
            self._retries.popleft()

    def record_call(self) -> None:
        with self._lock:
            now = self._clock()
            self._prune_locked(now)
            self._calls.append(now)

    def try_acquire(self) -> bool:
        with self._lock:
            now = self._clock()
            self._prune_locked(now)
            allowance = max(
                self.min_retries_per_window,
                int(len(self._calls) * self.max_ratio),
            )
            if len(self._retries) >= allowance:
                return False
            self._retries.append(now)
            return True

    def snapshot(self) -> dict[str, int | float]:
        with self._lock:
            now = self._clock()
            self._prune_locked(now)
            allowance = max(
                self.min_retries_per_window,
                int(len(self._calls) * self.max_ratio),
            )
            return {
                "calls": len(self._calls),
                "retries": len(self._retries),
                "allowance": allowance,
                "remaining": max(0, allowance - len(self._retries)),
                "window_seconds": self.window_seconds,
                "max_ratio": self.max_ratio,
            }

    def reset(self) -> None:
        with self._lock:
            self._calls.clear()
            self._retries.clear()


default_retry_budget = RetryBudget(
    window_seconds=_safe_float_env("RETRY_BUDGET_WINDOW_SECONDS", 60.0, minimum=1.0, allow_zero=False),
    max_ratio=_safe_float_env("RETRY_BUDGET_RATIO", 0.2, minimum=0.0, allow_zero=True),
    min_retries_per_window=_safe_nonneg_int_env("RETRY_BUDGET_MIN_RETRIES", 2),
)


def classify_retryable_error(error: Exception) -> bool:
    """Classify transient network/timeout/HTTP errors safe to retry."""
    if not isinstance(error, Exception):
        return False
    if isinstance(error, (TimeoutError, ConnectionError)):
        return True
    status = getattr(error, "status_code", None)
    if status is None:
        response = getattr(error, "response", None)
        status = getattr(response, "status_code", None)
    if isinstance(status, int) and not isinstance(status, bool):
        return status in RETRYABLE_STATUS_CODES
    # Match SDK / httpx transport error class names without importing optional SDKs here.
    return any(cls.__name__ in _RETRYABLE_ERROR_NAMES for cls in type(error).__mro__)


def _lookup_header_ci(headers: Any, target: str) -> Any:
    if not hasattr(headers, "items"):
        if hasattr(headers, "get"):
            return headers.get(target) or headers.get(target.lower())
        return None
    target_lower = target.lower()
    for k, v in headers.items():
        if isinstance(k, str) and k.lower() == target_lower:
            return v
    return None


def extract_retry_after(error: Exception, *, max_delay: float = 10.0) -> float | None:
    """Parse a numeric or HTTP-date Retry-After header from an HTTP error if available."""
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    raw = _lookup_header_ci(headers, "Retry-After")
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        delay = float(text)
    except ValueError:
        try:
            dt = parsedate_to_datetime(text)
        except (TypeError, ValueError):
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delay = (dt - datetime.now(timezone.utc)).total_seconds()
    if not math.isfinite(delay) or delay <= 0:
        return None
    return min(delay, max(0.0, max_delay))


def compute_backoff_delay(
    attempt: int,
    *,
    base_delay: float,
    max_delay: float,
    jitter: float = 0.0,
    error: Exception | None = None,
    rand: Callable[[float, float], float] = random.uniform,
) -> float:
    """Exponential backoff with optional jitter and bounded Retry-After floor."""
    safe_base = max(0.0, float(base_delay)) if math.isfinite(base_delay) else 0.0
    safe_max = max(0.0, float(max_delay)) if math.isfinite(max_delay) else 0.0
    exp = min(max(0, int(attempt) - 1), 30)
    delay = min(safe_base * (2 ** exp), safe_max)
    retry_after = extract_retry_after(error, max_delay=safe_max) if error is not None else None
    if retry_after is not None:
        delay = max(delay, retry_after)
    safe_jitter = min(max(float(jitter), 0.0), 1.0) if math.isfinite(jitter) else 0.0
    if safe_jitter > 0:
        spread = delay * safe_jitter
        lower_bound = retry_after if retry_after is not None else 0.0
        delay = max(lower_bound, min(safe_max, delay + rand(-spread, spread)))
    return delay


@dataclass
class RetryUsage:
    attempts: int = 0
    retries: int = 0
    usage_complete: bool = True
    failed_usage: dict[str, int] = field(default_factory=lambda: {
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "reasoning_tokens": 0,
    })


_current_usage: contextvars.ContextVar[RetryUsage | None] = contextvars.ContextVar(
    "model_retry_usage", default=None,
)


@contextmanager
def track_model_usage():
    stats = RetryUsage()
    token = _current_usage.set(stats)
    try:
        yield stats
    finally:
        _current_usage.reset(token)


def _reported_usage(error: Exception) -> dict[str, int] | None:
    """Read usage only if a provider error explicitly returned it."""
    response = getattr(error, "response", None)
    if response is None:
        return None
    try:
        payload = response.json()
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    usage = payload.get("usage") or payload.get("usage_metadata")
    if not isinstance(usage, dict):
        return None
    prompt = usage.get("input_tokens", usage.get("prompt_tokens"))
    completion = usage.get("output_tokens", usage.get("completion_tokens"))
    total = usage.get("total_tokens")
    if not all(
        isinstance(value, int) and not isinstance(value, bool) and value >= 0
        for value in (prompt, completion, total)
    ):
        return None
    output_details = usage.get("output_token_details")
    reasoning_raw = output_details.get("reasoning") if isinstance(output_details, dict) else 0
    reasoning = reasoning_raw if isinstance(reasoning_raw, int) and not isinstance(reasoning_raw, bool) else 0
    return {
        "input_tokens": prompt,
        "output_tokens": completion,
        "total_tokens": total,
        "reasoning_tokens": reasoning,
    }


def _record_failure(stats: RetryUsage | None, error: Exception) -> None:
    if stats is None:
        return
    usage = _reported_usage(error)
    if usage is None:
        stats.usage_complete = False
        return
    for name, value in usage.items():
        stats.failed_usage[name] += value


def _validate_retry_params(
    max_attempts: int,
    base_delay: float,
    max_delay: float,
    min_attempt_budget: float,
) -> None:
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")
    if not math.isfinite(base_delay) or base_delay < 0:
        raise ValueError("base_delay must be finite and non-negative")
    if not math.isfinite(max_delay) or max_delay < 0:
        raise ValueError("max_delay must be finite and non-negative")
    if not math.isfinite(min_attempt_budget) or min_attempt_budget < 0:
        raise ValueError("min_attempt_budget must be finite and non-negative")


def _can_retry_now(
    *,
    attempt: int,
    max_attempts: int,
    error: Exception,
    retryable: Callable[[Exception], bool],
    base_delay: float,
    max_delay: float,
    jitter: float,
    budget: RetryBudget | None,
    deadline: float | None,
    min_attempt_budget: float,
    clock: Callable[[], float],
    operation_name: str,
) -> float | None:
    if not retryable(error):
        metrics.inc("retry_exhausted_total", operation=operation_name, reason="non_retryable")
        return None
    if attempt >= max_attempts:
        metrics.inc("retry_exhausted_total", operation=operation_name, reason="max_attempts")
        return None

    delay = compute_backoff_delay(
        attempt,
        base_delay=base_delay,
        max_delay=max_delay,
        jitter=jitter,
        error=error,
    )
    if deadline is not None:
        remaining = deadline - clock()
        if remaining <= delay + min_attempt_budget:
            metrics.inc("retry_deadline_skipped_total", operation=operation_name)
            logger.warning(
                "model call retry skipped due to deadline; remaining=%.3fs delay=%.3fs min_budget=%.3fs",
                remaining, delay, min_attempt_budget,
            )
            return None

    if budget is not None and not budget.try_acquire():
        metrics.inc("retry_budget_denied_total", operation=operation_name)
        logger.warning(
            "model call retry denied by retry budget; operation=%s type=%s",
            operation_name, type(error).__name__,
        )
        return None

    return delay


def retry_sync(
    operation: Callable[[], Any],
    *,
    retryable: Callable[[Exception], bool],
    max_attempts: int,
    base_delay: float = 0.25,
    max_delay: float = 1.0,
    sleep: Callable[[float], None] = time.sleep,
    slot=None,
    budget: RetryBudget | None = None,
    deadline: float | None = None,
    min_attempt_budget: float = 0.0,
    jitter: float = 0.0,
    clock: Callable[[], float] = time.monotonic,
    operation_name: str = "model_call",
):
    """Retry transient model errors; release the model slot before backoff."""
    _validate_retry_params(max_attempts, base_delay, max_delay, min_attempt_budget)
    stats = _current_usage.get()
    if budget is not None:
        budget.record_call()
    for attempt in range(1, max_attempts + 1):
        if stats is not None:
            stats.attempts += 1
        metrics.inc("retry_attempts_total", operation=operation_name)
        try:
            with slot if slot is not None else nullcontext():
                return operation()
        except Exception as error:
            _record_failure(stats, error)
            delay = _can_retry_now(
                attempt=attempt,
                max_attempts=max_attempts,
                error=error,
                retryable=retryable,
                base_delay=base_delay,
                max_delay=max_delay,
                jitter=jitter,
                budget=budget,
                deadline=deadline,
                min_attempt_budget=min_attempt_budget,
                clock=clock,
                operation_name=operation_name,
            )
            if delay is None:
                raise
            if stats is not None:
                stats.retries += 1
            metrics.inc("retry_retries_total", operation=operation_name)
            logger.warning(
                "model call transient failure; retry=%s/%s delay=%.3fs type=%s",
                attempt, max_attempts - 1, delay, type(error).__name__,
            )
            # No model concurrency slot is held while sleeping.
            sleep(delay)


async def retry_async(
    operation: Callable[[], Any],
    *,
    retryable: Callable[[Exception], bool],
    max_attempts: int,
    base_delay: float = 0.25,
    max_delay: float = 1.0,
    sleep: Callable[[float], Any] = asyncio.sleep,
    slot=None,
    budget: RetryBudget | None = None,
    deadline: float | None = None,
    min_attempt_budget: float = 0.0,
    jitter: float = 0.0,
    clock: Callable[[], float] = time.monotonic,
    operation_name: str = "model_call",
):
    """Async model retry loop with the same attempt, budget, deadline, and usage semantics."""
    _validate_retry_params(max_attempts, base_delay, max_delay, min_attempt_budget)
    stats = _current_usage.get()
    if budget is not None:
        budget.record_call()
    for attempt in range(1, max_attempts + 1):
        if stats is not None:
            stats.attempts += 1
        metrics.inc("retry_attempts_total", operation=operation_name)
        try:
            if slot is None:
                return await operation()
            async with slot:
                return await operation()
        except Exception as error:
            _record_failure(stats, error)
            delay = _can_retry_now(
                attempt=attempt,
                max_attempts=max_attempts,
                error=error,
                retryable=retryable,
                base_delay=base_delay,
                max_delay=max_delay,
                jitter=jitter,
                budget=budget,
                deadline=deadline,
                min_attempt_budget=min_attempt_budget,
                clock=clock,
                operation_name=operation_name,
            )
            if delay is None:
                raise
            if stats is not None:
                stats.retries += 1
            metrics.inc("retry_retries_total", operation=operation_name)
            logger.warning(
                "model call transient failure; retry=%s/%s delay=%.3fs type=%s",
                attempt, max_attempts - 1, delay, type(error).__name__,
            )
            await sleep(delay)


def merge_retry_usage(usage: dict[str, Any] | None, stats: RetryUsage) -> dict[str, Any]:
    """Include provider-reported failed-attempt usage; mark unknown totals None."""
    result = dict(usage or {})
    if not stats.retries:
        return result
    if not stats.usage_complete:
        return {
            "input_tokens": None,
            "output_tokens": None,
            "total_tokens": None,
            "reasoning_tokens": None,
            "output_token_details": {"reasoning": None},
        }

    reasoning = result.get("reasoning_tokens")
    if reasoning is None:
        output_details = result.get("output_token_details")
        reasoning = output_details.get("reasoning") if isinstance(output_details, dict) else None
    for name in ("input_tokens", "output_tokens", "total_tokens"):
        value = result.get(name)
        extra = stats.failed_usage[name]
        result[name] = value + extra if isinstance(value, int) and not isinstance(value, bool) else None
    if isinstance(reasoning, int) and not isinstance(reasoning, bool):
        reasoning += stats.failed_usage["reasoning_tokens"]
    else:
        reasoning = None
    result["reasoning_tokens"] = reasoning
    result["output_token_details"] = {"reasoning": reasoning}
    return result
