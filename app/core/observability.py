"""Observability: LLM token usage, structured JSON logging, redaction, and metrics."""

from __future__ import annotations

import contextvars
import json
import logging
import math
import os
import re
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Literal


# ============================================================
# 1. Existing LLM Token Usage helpers (preserved verbatim)
# ============================================================

def extract_usage(
    usage: dict[str, Any] | None,
    prefix: Literal["router", "service"],
) -> dict[str, int | None]:
    """
    把不同来源的 usage 统一转换成 AppState 字段。

    Router 的 reasoning 位于：
        output_token_details.reasoning

    MCP Server 已把 reasoning 扁平化成：
        reasoning_tokens
    """

    usage = usage or {}
    output_details = usage.get("output_token_details") or {}

    reasoning_tokens = usage.get("reasoning_tokens")
    if reasoning_tokens is None:
        reasoning_tokens = output_details.get("reasoning")

    return {
        f"{prefix}_input_tokens": usage.get("input_tokens"),
        f"{prefix}_output_tokens": usage.get("output_tokens"),
        f"{prefix}_total_tokens": usage.get("total_tokens"),
        f"{prefix}_reasoning_tokens": reasoning_tokens,
    }


def empty_service_usage() -> dict[str, None]:
    """服务未调用或没有拿到 usage 时，明确记录为 None，而不是猜成 0。"""

    return {
        "service_input_tokens": None,
        "service_output_tokens": None,
        "service_total_tokens": None,
        "service_reasoning_tokens": None,
    }


def add_if_complete(
    first: int | None,
    second: int | None,
) -> int | None:
    """只有两部分数据都存在时才相加；缺任何一项都返回 None。"""

    if first is None or second is None:
        return None

    return first + second


def build_observed_request_usage(
    result: dict[str, Any],
) -> dict[str, int | None]:
    """
    计算当前“可观测到的”请求级 LLM Token Usage。

    fallback 正常情况下只调用 Router，因此 Router Usage 就是请求 Usage。
    rag/sql 需要 Router + Service 两部分都存在才能计算完整值。
    """

    route = result.get("route")

    router_input = result.get("router_input_tokens")
    router_output = result.get("router_output_tokens")
    router_total = result.get("router_total_tokens")
    router_reasoning = result.get("router_reasoning_tokens")

    if route == "fallback":
        return {
            "input_tokens": router_input,
            "output_tokens": router_output,
            "total_tokens": router_total,
            "reasoning_tokens": router_reasoning,
        }

    return {
        "input_tokens": add_if_complete(
            router_input,
            result.get("service_input_tokens"),
        ),
        "output_tokens": add_if_complete(
            router_output,
            result.get("service_output_tokens"),
        ),
        "total_tokens": add_if_complete(
            router_total,
            result.get("service_total_tokens"),
        ),
        "reasoning_tokens": add_if_complete(
            router_reasoning,
            result.get("service_reasoning_tokens"),
        ),
    }


# ============================================================
# 2. Request ID ContextVar propagation
# ============================================================

_REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,128}$")

request_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "request_id",
    default=None,
)


def sanitize_request_id(candidate: str | None) -> str:
    """Accept safe upstream X-Request-ID values; otherwise generate a UUID4."""
    if isinstance(candidate, str):
        if candidate != "-" and _REQUEST_ID_PATTERN.fullmatch(candidate):
            return candidate
    return str(uuid.uuid4())


def get_request_id() -> str | None:
    return request_id_var.get()


def set_request_id(request_id: str | None) -> contextvars.Token[str | None]:
    return request_id_var.set(request_id)


def reset_request_id(token: contextvars.Token[str | None]) -> None:
    request_id_var.reset(token)


# ============================================================
# 3. Sensitive data redaction
# ============================================================

REDACTED = "[REDACTED]"

# Token usage metric keys must remain readable in structured logs.
_SAFE_TOKEN_METRIC_KEYS = frozenset({
    "total_tokens",
    "input_tokens",
    "output_tokens",
    "reasoning_tokens",
    "prompt_tokens",
    "completion_tokens",
    "router_total_tokens",
    "router_input_tokens",
    "router_output_tokens",
    "router_reasoning_tokens",
    "service_total_tokens",
    "service_input_tokens",
    "service_output_tokens",
    "service_reasoning_tokens",
    "observed_request_total_tokens",
    "max_tokens",
})

_SENSITIVE_KEY_SUBSTRINGS = (
    "access_token",
    "refresh_token",
    "id_token",
    "auth_token",
    "api_token",
    "metrics_token",
    "bearer",
    "api_key",
    "apikey",
    "api-key",
    "x-api-key",
    "x-session-key",
    "x-metrics-token",
    "session_key",
    "session-key",
    "authorization",
    "cookie",
    "set-cookie",
    "password",
    "passwd",
    "secret",
)

# Linear-time regexes (anchored lookbehind prevents O(n^2) restarts at _ / -).
_AUTH_HEADER_RE = re.compile(
    r"(?i)((?:['\"]?)authorization(?:['\"]?)\s*[:=]\s*['\"]?(?:bearer|basic|digest|token)\s+)"
    r"((?:[A-Za-z0-9_-]+\s*=\s*(?:\"[^\"]*\"|'[^']*'|[^\s'\",;}{]+)|[^\s'\"\r\n,;}{]+)"
    r"(?:\s*,\s*[A-Za-z0-9_-]+\s*=\s*(?:\"[^\"]*\"|'[^']*'|[^\s'\",;}{]+))*)"
)
_BEARER_RE = re.compile(r"(?i)(\bbearer\s+)[A-Za-z0-9._~+/=-]+")
_COOKIE_HEADER_RE = re.compile(
    r"(?i)((?:['\"]?)(?:set-)?cookie(?:['\"]?)\s*[:=]\s*)"
    r"((?:\"[^\"]*\"|'[^']*'|[^;\r\n\"'}{]+(?:\s*;\s*[A-Za-z0-9_.-]+=[^;\s\r\n\"'}{]+)*))"
)
_SK_KEY_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b")
_KV_SECRET_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9_-])"
    r"(['\"]?)"
    r"([A-Za-z0-9_-]*(?:api[_-]?key|x-api-key|x-session-key|x-metrics-token|"
    r"access[_-]?token|refresh[_-]?token|id[_-]?token|auth[_-]?token|api[_-]?token|"
    r"metrics[_-]?token|session[_-]?key|password|passwd|secret|token))"
    r"\1(\s*[:=]\s*)"
    r"(\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'|[^\s'\",;}{]+)"
)


def is_sensitive_key(key: str) -> bool:
    normalized = str(key).strip().lower()
    if normalized in _SAFE_TOKEN_METRIC_KEYS:
        return False
    if normalized == "token" or normalized.endswith("_token"):
        return True
    return any(part in normalized for part in _SENSITIVE_KEY_SUBSTRINGS)


def _replace_kv_secret(match: re.Match[str]) -> str:
    quote = match.group(1)
    key = match.group(2)
    sep = match.group(3)
    raw_val = match.group(4)
    if key.strip().lower() in _SAFE_TOKEN_METRIC_KEYS:
        return match.group(0)
    if len(raw_val) >= 2 and raw_val[0] in ("'", '"') and raw_val[-1] == raw_val[0]:
        return f"{quote}{key}{quote}{sep}{raw_val[0]}{REDACTED}{raw_val[-1]}"
    return f"{quote}{key}{quote}{sep}{REDACTED}"


def redact_text(value: str) -> str:
    """Redact credentials, tokens, cookies, JSON secrets, and API key patterns from text."""
    if not value:
        return value
    result = _AUTH_HEADER_RE.sub(rf"\1{REDACTED}", value)
    result = _BEARER_RE.sub(rf"\1{REDACTED}", result)
    result = _COOKIE_HEADER_RE.sub(rf"\1{REDACTED}", result)
    result = _SK_KEY_RE.sub(REDACTED, result)
    result = _KV_SECRET_RE.sub(_replace_kv_secret, result)
    return result


def redact_value(value: Any, *, depth: int = 0) -> Any:
    """Recursively redact sensitive keys/values inside mappings and sequences."""
    if depth > 6:
        return REDACTED
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for k, v in value.items():
            if is_sensitive_key(str(k)):
                sanitized[str(k)] = REDACTED
            else:
                sanitized[str(k)] = redact_value(v, depth=depth + 1)
        return sanitized
    if isinstance(value, (list, tuple)):
        return [redact_value(item, depth=depth + 1) for item in value]
    return value


# ============================================================
# 4. Structured JSON & Text log formatters
# ============================================================

_RESERVED_LOG_ATTRS = frozenset({
    "args", "asctime", "created", "exc_info", "exc_text", "filename",
    "funcName", "levelname", "levelno", "lineno", "module", "msecs",
    "message", "msg", "name", "pathname", "process", "processName",
    "relativeCreated", "stack_info", "thread", "threadName", "taskName",
})


class RequestContextFilter(logging.Filter):
    """Attach the active ContextVar request_id to every emitted LogRecord."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not getattr(record, "request_id", None):
            record.request_id = get_request_id() or "-"
        return True


class RedactingJsonFormatter(logging.Formatter):
    """Single-line JSON log formatter with request_id and secret redaction."""

    def format(self, record: logging.LogRecord) -> str:
        message = redact_text(record.getMessage())
        request_id = getattr(record, "request_id", None) or get_request_id()
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "request_id": request_id if request_id and request_id != "-" else None,
            "message": message,
        }
        for key, value in record.__dict__.items():
            if key in _RESERVED_LOG_ATTRS or key in payload or key.startswith("_"):
                continue
            if is_sensitive_key(key):
                payload[key] = REDACTED
            else:
                try:
                    json.dumps(value)
                    payload[key] = redact_value(value)
                except (TypeError, ValueError):
                    payload[key] = redact_text(str(value))
        if record.exc_info:
            payload["exception"] = redact_text(self.formatException(record.exc_info))
        if record.stack_info:
            payload["stack"] = redact_text(self.formatStack(record.stack_info))
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


class RedactingTextFormatter(logging.Formatter):
    """Human-readable fallback formatter with request_id and secret redaction."""

    def __init__(self) -> None:
        super().__init__(
            fmt="%(asctime)s | %(levelname)s | req=%(request_id)s | %(name)s | %(message)s"
        )

    def format(self, record: logging.LogRecord) -> str:
        if not getattr(record, "request_id", None):
            record.request_id = get_request_id() or "-"
        return redact_text(super().format(record))


def configure_logging(
    *,
    log_format: str | None = None,
    level: str | int | None = None,
) -> logging.Logger:
    """Configure root logging with redaction and request_id propagation."""
    chosen_format = (log_format or os.getenv("LOG_FORMAT", "json")).strip().lower()
    raw_level = level if level is not None else os.getenv("LOG_LEVEL", "INFO")
    resolved_level = (
        getattr(logging, raw_level.strip().upper(), logging.INFO)
        if isinstance(raw_level, str)
        else int(raw_level)
    )

    formatter: logging.Formatter = (
        RedactingTextFormatter() if chosen_format == "text" else RedactingJsonFormatter()
    )
    root = logging.getLogger()
    root.setLevel(resolved_level)
    if not root.handlers:
        handler = logging.StreamHandler()
        root.addHandler(handler)
    context_filter = RequestContextFilter()
    for handler in root.handlers:
        handler.setFormatter(formatter)
        if not any(isinstance(f, RequestContextFilter) for f in handler.filters):
            handler.addFilter(context_filter)
    return root


# ============================================================
# 5. Thread-safe in-process MetricsRegistry (Prometheus + JSON)
# ============================================================

DEFAULT_LATENCY_BUCKETS: tuple[float, ...] = (
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0,
)

_METRIC_NAME_RE = re.compile(r"^[a-zA-Z_:][a-zA-Z0-9_:]*$")
_LABEL_KEY_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")
_RESERVED_LABEL_KEYS = frozenset({"le", "__name__"})


def _escape_prom_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _escape_prom_help(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n")


def _format_prom_float(value: float) -> str:
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "+Inf" if value > 0 else "-Inf"
    return str(value)


def _format_labels(labels: tuple[tuple[str, str], ...]) -> str:
    if not labels:
        return ""
    body = ",".join(f'{k}="{_escape_prom_label(v)}"' for k, v in labels)
    return "{" + body + "}"


def _normalize_labels(labels: dict[str, Any], *, allow_le: bool = False) -> tuple[tuple[str, str], ...]:
    items = []
    for k, v in labels.items():
        if not _LABEL_KEY_RE.match(k):
            raise ValueError(f"Invalid metric label name: {k}")
        if not allow_le and k in _RESERVED_LABEL_KEYS:
            raise ValueError(f"Reserved metric label name: {k}")
        items.append((k, str(v)))
    return tuple(sorted(items))


class MetricsRegistry:
    """Thread-safe counter, gauge, and histogram registry with Prometheus export."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[str, dict[tuple[tuple[str, str], ...], float]] = {}
        self._gauges: dict[str, dict[tuple[tuple[str, str], ...], float]] = {}
        self._histograms: dict[str, dict[tuple[tuple[str, str], ...], dict[str, Any]]] = {}
        self._help: dict[str, str] = {}
        self._types: dict[str, str] = {}

    def _register_meta(self, name: str, metric_type: str, help_text: str | None = None) -> None:
        if not _METRIC_NAME_RE.match(name):
            raise ValueError(f"Invalid metric name: {name}")
        existing = self._types.get(name)
        if existing is not None and existing != metric_type:
            raise ValueError(f"Metric {name} already registered as {existing}, not {metric_type}")
        self._types[name] = metric_type
        if help_text and name not in self._help:
            self._help[name] = help_text

    def inc(self, name: str, value: float = 1.0, help_text: str | None = None, **labels: Any) -> None:
        val = float(value)
        if not math.isfinite(val) or val < 0:
            raise ValueError("Counter increment must be finite and non-negative")
        key = _normalize_labels(labels)
        with self._lock:
            self._register_meta(name, "counter", help_text)
            series = self._counters.setdefault(name, {})
            series[key] = series.get(key, 0.0) + val

    def set_gauge(self, name: str, value: float, help_text: str | None = None, **labels: Any) -> None:
        val = float(value)
        if not math.isfinite(val):
            raise ValueError("Gauge value must be finite")
        key = _normalize_labels(labels)
        with self._lock:
            self._register_meta(name, "gauge", help_text)
            series = self._gauges.setdefault(name, {})
            series[key] = val

    def inc_gauge(self, name: str, delta: float = 1.0, help_text: str | None = None, **labels: Any) -> None:
        val = float(delta)
        if not math.isfinite(val):
            raise ValueError("Gauge delta must be finite")
        key = _normalize_labels(labels)
        with self._lock:
            self._register_meta(name, "gauge", help_text)
            series = self._gauges.setdefault(name, {})
            series[key] = series.get(key, 0.0) + val

    def observe(
        self,
        name: str,
        value: float,
        buckets: tuple[float, ...] = DEFAULT_LATENCY_BUCKETS,
        help_text: str | None = None,
        **labels: Any,
    ) -> None:
        val = float(value)
        if not math.isfinite(val):
            raise ValueError("Histogram observation must be finite")
        key = _normalize_labels(labels)
        sorted_buckets = tuple(sorted({float(b) for b in buckets if math.isfinite(float(b))}))
        with self._lock:
            self._register_meta(name, "histogram", help_text)
            series = self._histograms.setdefault(name, {})
            entry = series.get(key)
            if entry is None:
                entry = {
                    "buckets": sorted_buckets,
                    "counts": [0 for _ in sorted_buckets],
                    "count": 0,
                    "sum": 0.0,
                }
                series[key] = entry
            for idx, bound in enumerate(entry["buckets"]):
                if val <= bound:
                    entry["counts"][idx] += 1
            entry["count"] += 1
            entry["sum"] += val

    def get_counter(self, name: str, **labels: Any) -> float:
        key = _normalize_labels(labels)
        with self._lock:
            return self._counters.get(name, {}).get(key, 0.0)

    def get_gauge(self, name: str, **labels: Any) -> float:
        key = _normalize_labels(labels)
        with self._lock:
            return self._gauges.get(name, {}).get(key, 0.0)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            counters = {
                name: [
                    {"labels": dict(lbls), "value": val}
                    for lbls, val in sorted(series.items())
                ]
                for name, series in sorted(self._counters.items())
            }
            gauges = {
                name: [
                    {"labels": dict(lbls), "value": val}
                    for lbls, val in sorted(series.items())
                ]
                for name, series in sorted(self._gauges.items())
            }
            histograms = {
                name: [
                    {
                        "labels": dict(lbls),
                        "count": entry["count"],
                        "sum": round(entry["sum"], 6),
                        "buckets": {
                            str(b): c
                            for b, c in zip(entry["buckets"], entry["counts"])
                        },
                    }
                    for lbls, entry in sorted(series.items())
                ]
                for name, series in sorted(self._histograms.items())
            }
            return {
                "counters": counters,
                "gauges": gauges,
                "histograms": histograms,
            }

    def render_prometheus(self) -> str:
        lines: list[str] = []
        with self._lock:
            for name in sorted(self._types.keys()):
                metric_type = self._types[name]
                help_text = _escape_prom_help(self._help.get(name, f"Metric {name}"))
                lines.append(f"# HELP {name} {help_text}")
                lines.append(f"# TYPE {name} {metric_type}")
                if metric_type == "counter":
                    for lbls, val in sorted(self._counters.get(name, {}).items()):
                        lines.append(f"{name}{_format_labels(lbls)} {_format_prom_float(val)}")
                elif metric_type == "gauge":
                    for lbls, val in sorted(self._gauges.get(name, {}).items()):
                        lines.append(f"{name}{_format_labels(lbls)} {_format_prom_float(val)}")
                elif metric_type == "histogram":
                    for lbls, entry in sorted(self._histograms.get(name, {}).items()):
                        for bound, count in zip(entry["buckets"], entry["counts"]):
                            bucket_lbls = tuple(sorted((*lbls, ("le", _format_prom_float(bound)))))
                            lines.append(f"{name}_bucket{_format_labels(bucket_lbls)} {count}")
                        inf_lbls = tuple(sorted((*lbls, ("le", "+Inf"))))
                        lines.append(f"{name}_bucket{_format_labels(inf_lbls)} {entry['count']}")
                        lines.append(f"{name}_sum{_format_labels(lbls)} {entry['sum']:.6f}")
                        lines.append(f"{name}_count{_format_labels(lbls)} {entry['count']}")
        return "\n".join(lines) + ("\n" if lines else "")

    def reset(self) -> None:
        with self._lock:
            self._counters.clear()
            self._gauges.clear()
            self._histograms.clear()
            self._help.clear()
            self._types.clear()


metrics = MetricsRegistry()
