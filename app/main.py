import asyncio
import logging
import math
import os
import secrets
import sqlite3
import time
from collections import deque

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Security, status
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field, field_validator

from app.api.sessions import (
    _build_initial_state,
    create_session_router,
    optional_authenticated_user,
    session_lifespan,
)
from app.api.streaming import create_streaming_router
from app.core.config import (
    APP_API_KEY,
    CONCURRENCY_RETRY_AFTER_SECONDS,
    CONCURRENCY_WAIT_SECONDS,
    END_TO_END_TIMEOUT_SECONDS,
    MAX_CONCURRENT_REQUESTS,
    RATE_LIMIT_REQUESTS,
    RATE_LIMIT_WINDOW_SECONDS,
)
from app.core.observability import (
    build_observed_request_usage,
    configure_logging,
    metrics,
    reset_request_id,
    sanitize_request_id,
    set_request_id,
)
from app.core.paths import SHOP_DB
from app.core.rate_limit import (
    TokenBucketLimiter,
    check_sliding_window,
    hash_client_id,
)
from app.workflow.graph import (
    RECURSION_LIMIT,
    app as workflow,
)


# ============================================================
# 1. 基础配置与结构化日志
# ============================================================

configure_logging()
logger = logging.getLogger(__name__)

ask_semaphore = asyncio.BoundedSemaphore(MAX_CONCURRENT_REQUESTS)
rate_limit_buckets: dict[str, deque[float]] = {}
rate_limit_lock = asyncio.Lock()

def _safe_positive_int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(1, int(raw.strip()))
    except ValueError:
        return default


def _safe_positive_float_env(name: str, default: float, *, minimum: float = 0.0) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        parsed = float(raw.strip())
    except ValueError:
        return default
    if not math.isfinite(parsed) or parsed <= 0:
        return default
    return max(minimum, parsed)


MAX_RATE_LIMIT_KEYS = _safe_positive_int_env("RATE_LIMIT_MAX_KEYS", 4096)
RATE_LIMIT_IDLE_TTL_SECONDS = _safe_positive_float_env(
    "RATE_LIMIT_IDLE_TTL_SECONDS",
    600.0,
    minimum=float(RATE_LIMIT_WINDOW_SECONDS),
)
token_bucket_limiter = TokenBucketLimiter(
    rate_per_second=max(0.01, float(RATE_LIMIT_REQUESTS) / max(1, RATE_LIMIT_WINDOW_SECONDS)),
    capacity=max(1.0, float(RATE_LIMIT_REQUESTS)),
    max_keys=MAX_RATE_LIMIT_KEYS,
    idle_ttl_seconds=RATE_LIMIT_IDLE_TTL_SECONDS,
)

DB_PATH = SHOP_DB


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


_ALLOWED_HTTP_METHODS = frozenset({"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"})


def _safe_retry_after_env() -> str:
    raw = os.getenv("CONCURRENCY_RETRY_AFTER_SECONDS")
    if raw is None or not raw.strip():
        return str(CONCURRENCY_RETRY_AFTER_SECONDS)
    try:
        return str(max(1, int(raw.strip())))
    except ValueError:
        return str(CONCURRENCY_RETRY_AFTER_SECONDS)


# ============================================================
# 2. FastAPI
# ============================================================

app = FastAPI(
    title="AI Data Assistant API",
    version="1.0.0",
    lifespan=session_lifespan,
)

api_key_header = APIKeyHeader(
    name="X-API-Key",
    auto_error=False,
    scheme_name="AppAPIKey",
)


def verify_api_key(
    api_key: str | None = Security(api_key_header),
) -> str:
    if not APP_API_KEY:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Application authentication not configured",
        )

    if api_key is None or not secrets.compare_digest(api_key.encode("utf-8"), APP_API_KEY.encode("utf-8")):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API Key",
        )

    return api_key


def verify_metrics_access(request: Request) -> None:
    """Protect /metrics fail-closed unless METRICS_ALLOW_UNAUTHENTICATED is explicitly true."""
    configured_token = os.getenv("METRICS_TOKEN", "").strip()
    if not configured_token:
        if not _env_flag("METRICS_ALLOW_UNAUTHENTICATED", default=False):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Metrics authentication not configured",
            )
        return

    supplied = request.headers.get("X-Metrics-Token")
    if not supplied:
        auth = request.headers.get("Authorization", "")
        if auth.lower().startswith("bearer "):
            supplied = auth[7:].strip()

    if not supplied or not secrets.compare_digest(
        supplied.encode("utf-8"), configured_token.encode("utf-8"),
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid metrics token",
        )


async def with_request_timeout(awaitable):
    try:
        return await asyncio.wait_for(
            awaitable,
            timeout=END_TO_END_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError as exc:
        metrics.inc("request_timeouts_total", endpoint="ask")
        raise HTTPException(status_code=504, detail="END_TO_END_TIMEOUT") from exc


async def limit_concurrency():
    acquired = False
    try:
        await asyncio.wait_for(
            ask_semaphore.acquire(),
            timeout=CONCURRENCY_WAIT_SECONDS,
        )
        acquired = True
        metrics.inc("rate_limit_requests_total", limiter="concurrency", outcome="allowed")
        metrics.inc_gauge("concurrency_in_flight", 1.0)
        yield
    except asyncio.TimeoutError:
        metrics.inc("rate_limit_requests_total", limiter="concurrency", outcome="rejected")
        retry_after = _safe_retry_after_env()
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Server is busy, please retry later",
            headers={"Retry-After": retry_after},
        )
    finally:
        if acquired:
            ask_semaphore.release()
            metrics.inc_gauge("concurrency_in_flight", -1.0)


async def limit_rate(
    api_key: str = Depends(verify_api_key),
) -> None:
    if not _env_flag("RATE_LIMIT_ENABLED", default=True):
        metrics.inc("rate_limit_requests_total", limiter="disabled", outcome="allowed")
        return

    client_id = hash_client_id(api_key)
    mode = os.getenv("RATE_LIMIT_MODE", "sliding_window").strip().lower()

    if mode == "token_bucket":
        token_bucket_limiter.configure(
            rate_per_second=max(0.01, float(RATE_LIMIT_REQUESTS) / max(1, RATE_LIMIT_WINDOW_SECONDS)),
            capacity=max(1.0, float(RATE_LIMIT_REQUESTS)),
        )
        decision = token_bucket_limiter.consume(client_id)
    else:
        if mode != "sliding_window":
            logger.warning("unknown RATE_LIMIT_MODE=%r; falling back to sliding_window", mode)
        now = time.monotonic()
        async with rate_limit_lock:
            decision = check_sliding_window(
                rate_limit_buckets,
                client_id=client_id,
                now=now,
                max_requests=RATE_LIMIT_REQUESTS,
                window_seconds=RATE_LIMIT_WINDOW_SECONDS,
                max_keys=MAX_RATE_LIMIT_KEYS,
            )

    if not decision.allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded",
            headers={"Retry-After": str(max(decision.retry_after, 1))},
        )


# ============================================================
# 3. 请求 / 响应模型
# ============================================================

class AskRequest(BaseModel):
    """
    /ask 接口的输入模型。

    当前限制：
    1. question 必须是字符串
    2. 去掉首尾空白后不能为空
    3. 最长 1000 个字符
    """

    question: str = Field(
        ...,
        min_length=1,
        max_length=1000,
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question 不能为空")
        return value


class AskResponse(BaseModel):
    request_id: str
    route: str | None
    answer: str
    sources: list[str]
    error: str | None
    error_code: str | None
    total_cost: float
    router_tokens: dict
    service_tokens: dict
    observed_request_tokens: dict


app.include_router(
    create_streaming_router(
        AskRequest, lambda: workflow, RECURSION_LIMIT, limit_rate, limit_concurrency,
    )
)


# ============================================================
# 4. Request ID / Metrics / Security Header Middleware
# ============================================================

def _route_label(request: Request) -> str:
    route = request.scope.get("route")
    path = getattr(route, "path", None)
    return path if isinstance(path, str) else "unmatched"


@app.middleware("http")
async def request_context_middleware(request: Request, call_next):
    request_id = sanitize_request_id(request.headers.get("X-Request-ID"))
    request.state.request_id = request_id
    ctx_token = set_request_id(request_id)

    start = time.perf_counter()
    metrics.inc_gauge("http_in_flight_requests", 1.0)

    logger.info(
        "http request start | method=%s | path=%s",
        request.method,
        request.url.path,
    )

    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        cost = time.perf_counter() - start
        response.headers["X-Request-ID"] = request_id
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        logger.info(
            "http request end | status_code=%s | cost=%.3fs",
            status_code,
            cost,
        )
        return response
    except asyncio.CancelledError:
        status_code = 499
        cost = time.perf_counter() - start
        metrics.inc("request_cancellations_total", endpoint="http")
        logger.warning("http request cancelled | cost=%.3fs", cost)
        raise
    except Exception:
        cost = time.perf_counter() - start
        logger.exception("http request end | status=error | cost=%.3fs", cost)
        raise
    finally:
        elapsed = time.perf_counter() - start
        route_tpl = _route_label(request)
        method_label = request.method if request.method in _ALLOWED_HTTP_METHODS else "OTHER"
        metrics.inc_gauge("http_in_flight_requests", -1.0)
        metrics.inc(
            "http_requests_total",
            help_text="Total HTTP requests processed",
            method=method_label,
            path=route_tpl,
            status=str(status_code),
        )
        metrics.observe(
            "http_request_duration_seconds",
            elapsed,
            help_text="HTTP request latency in seconds",
            method=method_label,
            path=route_tpl,
        )
        reset_request_id(ctx_token)


# ============================================================
# 5. Liveness & Metrics
# ============================================================

@app.get("/health/live")
def health_live() -> dict:
    return {"status": "alive"}


@app.get("/metrics")
def get_metrics(
    request: Request,
    output_format: str = Query(default="prometheus", alias="format"),
):
    verify_metrics_access(request)
    normalized_format = output_format.strip().lower()
    if normalized_format == "json":
        return JSONResponse(content=metrics.snapshot())
    if normalized_format == "prometheus":
        return PlainTextResponse(
            content=metrics.render_prometheus(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )
    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail="Unsupported metrics format; use 'prometheus' or 'json'",
    )


# ============================================================
# 6. Readiness 辅助函数
# ============================================================

def check_database() -> tuple[bool, str]:
    try:
        if not DB_PATH.exists():
            return (False, "database file not found")
        conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True, timeout=2)
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT 1")
            cursor.fetchone()
        finally:
            conn.close()
        return (True, "ok")
    except Exception as exc:
        # Avoid returning raw filesystem/driver exception strings to callers.
        logger.warning("readiness database check failed | type=%s", type(exc).__name__)
        return (False, "database unavailable")


def check_llm_config() -> tuple[bool, str]:
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        return (False, "DASHSCOPE_API_KEY missing")
    return (True, "configured")


# ============================================================
# 7. Readiness
# ============================================================

@app.get("/health/ready")
def health_ready():
    db_ok, db_message = check_database()
    llm_ok, llm_message = check_llm_config()
    ready = db_ok and llm_ok

    body = {
        "status": "ready" if ready else "not_ready",
        "checks": {
            "database": {"ok": db_ok, "message": db_message},
            "llm_config": {"ok": llm_ok, "message": llm_message},
        },
    }

    if ready:
        return body
    return JSONResponse(status_code=503, content=body)


# ============================================================
# 8. AI 主接口
# ============================================================

def _require_debug_endpoints() -> None:
    if not _env_flag("ENABLE_DEBUG_ENDPOINTS", default=False):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not Found")


@app.get("/rate-limit-test")
async def rate_limit_test(
    _: None = Depends(_require_debug_endpoints),
    __: None = Depends(limit_rate),
):
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
async def ask(
    body: AskRequest,
    request: Request,
    user_id: str | None = Depends(optional_authenticated_user),
    _: None = Depends(limit_rate),
    __: None = Depends(limit_concurrency),
):
    request_id = request.state.request_id
    start = time.perf_counter()

    try:
        result = await with_request_timeout(
            workflow.ainvoke(
                _build_initial_state(body.question, request_id, user_id),
                config={"recursion_limit": RECURSION_LIMIT},
            )
        )
    except asyncio.CancelledError:
        metrics.inc("request_cancellations_total", endpoint="ask")
        logger.warning("ai request cancelled | cost=%.3fs", time.perf_counter() - start)
        raise

    total_cost = time.perf_counter() - start
    observed_usage = build_observed_request_usage(result)
    status_label = "error" if (result.get("error") or result.get("error_code")) else "success"
    route_label = result.get("route") or "unknown"

    metrics.inc(
        "route_requests_total",
        endpoint="ask",
        route=route_label,
        outcome=status_label,
    )
    total_tokens = observed_usage.get("total_tokens")
    if isinstance(total_tokens, int) and not isinstance(total_tokens, bool) and total_tokens >= 0:
        metrics.inc("observed_tokens_total", value=total_tokens, route=route_label)

    logger.info(
        "ai request end | route=%s | status=%s | error_code=%s | total_cost=%.3fs | "
        "router_total_tokens=%s | service_total_tokens=%s | observed_request_total_tokens=%s",
        result.get("route"),
        status_label,
        result.get("error_code"),
        total_cost,
        result.get("router_total_tokens"),
        result.get("service_total_tokens"),
        observed_usage.get("total_tokens"),
    )

    return AskResponse(
        request_id=request_id,
        route=result.get("route"),
        answer=result.get("answer", ""),
        sources=result.get("sources", []),
        error=result.get("error"),
        error_code=result.get("error_code"),
        total_cost=round(total_cost, 3),
        router_tokens={
            "input": result.get("router_input_tokens"),
            "output": result.get("router_output_tokens"),
            "total": result.get("router_total_tokens"),
            "reasoning": result.get("router_reasoning_tokens"),
        },
        service_tokens={
            "input": result.get("service_input_tokens"),
            "output": result.get("service_output_tokens"),
            "total": result.get("service_total_tokens"),
            "reasoning": result.get("service_reasoning_tokens"),
        },
        observed_request_tokens={
            "input": observed_usage.get("input_tokens"),
            "output": observed_usage.get("output_tokens"),
            "total": observed_usage.get("total_tokens"),
            "reasoning": observed_usage.get("reasoning_tokens"),
        },
    )


# ============================================================
# 线程接口：新增受保护会话路由（保留原 /ask 不变）
# ============================================================
app.include_router(
    create_session_router(verify_api_key, limit_rate, limit_concurrency)
)
