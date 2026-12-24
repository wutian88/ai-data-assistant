"""Stage events and chunked final answers; never stream SQL or tool arguments."""
import asyncio
import json
import logging
import time
from contextlib import aclosing
from typing import Any, Callable

import anyio
from fastapi import APIRouter, Depends, Request
from starlette.requests import ClientDisconnect
from starlette.responses import StreamingResponse

from app.api.sessions import _build_initial_state, optional_authenticated_user
from app.core.config import END_TO_END_TIMEOUT_SECONDS
from app.core.observability import build_observed_request_usage, metrics

logger = logging.getLogger(__name__)
ANSWER_CHUNK_CHARS = 80


def sse_event(event: str, data: dict) -> str:
    # json.dumps escapes embedded newlines, so one payload cannot inject events.
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


class DisconnectAwareResponse(StreamingResponse):
    """Cancel the graph even if the client disconnects while no body is ready.

    Watch receive on all ASGI versions, including 2.4 where StreamingResponse
    normally detects disconnect only on the next send. Explicitly close the
    iterator on send errors too; its finally block closes the graph iterator.
    """

    async def __call__(self, scope, receive, send):
        try:
            async with anyio.create_task_group() as tasks:
                async def transmit():
                    try:
                        await self.stream_response(send)
                    except (OSError, anyio.BrokenResourceError, ClientDisconnect):
                        # A disconnected transport cannot receive an error event.
                        pass
                    finally:
                        tasks.cancel_scope.cancel()

                tasks.start_soon(transmit)
                await self.listen_for_disconnect(receive)
                tasks.cancel_scope.cancel()
        finally:
            with anyio.CancelScope(shield=True):
                await self.body_iterator.aclose()


def _is_real_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


async def _answer_events_impl(
    workflow,
    question: str,
    request_id: str,
    recursion_limit: int,
    user_id: str | None = None,
    is_disconnected: Callable[[], Any] | None = None,
    timeout_ctx: asyncio.Timeout | None = None,
):
    started = time.perf_counter()
    state = _build_initial_state(question, request_id, user_id)
    outcome = "cancelled"
    done_emitted = False
    first_delta = None
    logger.info("[%s] stream connected | usage=null", request_id)
    try:
        logger.info("[%s] stream first_status | elapsed=%.3fs", request_id, time.perf_counter() - started)
        yield sse_event("status", {"stage": "routing"})
        updates = workflow.astream(
            state.copy(), config={"recursion_limit": recursion_limit}, stream_mode="updates",
        )
        async with aclosing(updates):
            async for update in updates:
                if is_disconnected is not None and await is_disconnected():
                    outcome = "cancelled"
                    return
                for node, values in update.items():
                    if not isinstance(values, dict):
                        raise ValueError("Invalid graph update")
                    state.update(values)
                    if state.get("error") or state.get("error_code"):
                        outcome = "error"
                        # Return a stable code, never the raw exception or SQL.
                        code = state.get("error_code") or "INTERNAL_ERROR"
                        yield sse_event("error", {"error_code": code, "request_id": request_id})
                        return
                    if node == "classify":
                        stage = {"rag": "retrieving", "sql": "querying"}.get(state.get("route"))
                        if stage:
                            yield sse_event("status", {"stage": stage})

        answer = state.get("answer")
        if state.get("route") not in {"rag", "sql", "fallback"} or not isinstance(answer, str) or not answer:
            raise ValueError("Graph did not complete an answer")
        # Only a completed graph answer is emitted; SQL/JSON tools remain atomic.
        for offset in range(0, len(answer), ANSWER_CHUNK_CHARS):
            if is_disconnected is not None and await is_disconnected():
                outcome = "cancelled"
                return
            if first_delta is None:
                first_delta = time.perf_counter() - started
                logger.info("[%s] stream first_delta | elapsed=%.3fs", request_id, first_delta)
            yield sse_event("delta", {"text": answer[offset:offset + ANSWER_CHUNK_CHARS]})
            await asyncio.sleep(0)  # Cancellation point; no artificial typing delay.
        observed_usage = build_observed_request_usage(state)
        total_tokens = observed_usage.get("total_tokens")
        if _is_real_int(total_tokens) and total_tokens >= 0:
            metrics.inc("observed_tokens_total", value=total_tokens, route=state["route"])
        outcome = "completed"
        done_emitted = True
        yield sse_event("done", {
            "status": "completed", "request_id": request_id, "route": state["route"],
            "sources": state.get("sources") or [],
            "usage": observed_usage,
        })
    except asyncio.CancelledError:
        if timeout_ctx is not None and timeout_ctx.expired():
            outcome = "timeout"
            metrics.inc("request_timeouts_total", endpoint="ask_stream")
        else:
            outcome = "cancelled"
        raise
    except TimeoutError:
        outcome = "timeout"
        metrics.inc("request_timeouts_total", endpoint="ask_stream")
        raise
    except Exception as exc:
        outcome = "error"
        logger.warning("[%s] stream failed | exception_type=%s", request_id, type(exc).__name__)
        if not done_emitted:
            yield sse_event("error", {"error_code": "INTERNAL_ERROR", "request_id": request_id})
    finally:
        if outcome == "cancelled":
            metrics.inc("request_cancellations_total", endpoint="ask_stream")
        metrics.inc(
            "route_requests_total",
            endpoint="ask_stream",
            route=state.get("route") or "unknown",
            outcome=outcome,
        )
        logger.info(
            "[%s] stream end | status=%s | elapsed=%.3fs | first_delta=%s | usage=%s",
            request_id, outcome, time.perf_counter() - started, first_delta,
            json.dumps(build_observed_request_usage(state)),
        )


async def answer_events(
    workflow,
    question: str,
    request_id: str,
    recursion_limit: int,
    user_id: str | None = None,
    is_disconnected: Callable[[], Any] | None = None,
):
    """Apply the same end-to-end budget to graph work and SSE delivery."""
    timeout_ctx = asyncio.timeout(END_TO_END_TIMEOUT_SECONDS)
    done_seen = False
    events = _answer_events_impl(
        workflow, question, request_id, recursion_limit, user_id,
        is_disconnected=is_disconnected,
        timeout_ctx=timeout_ctx,
    )
    try:
        async with aclosing(events):
            async with timeout_ctx:
                async for event in events:
                    if event.startswith("event: done\n"):
                        done_seen = True
                    yield event
    except TimeoutError:
        if not done_seen:
            yield sse_event("error", {
                "error_code": "END_TO_END_TIMEOUT",
                "request_id": request_id,
            })


def create_streaming_router(request_model, get_workflow: Callable, recursion_limit: int,
                            limit_rate: Callable, limit_concurrency: Callable) -> APIRouter:
    router = APIRouter(tags=["Streaming answers"])

    @router.post("/ask/stream")
    async def ask_stream(
        body: request_model,
        request: Request,
        _: None = Depends(limit_rate),
        # Keep the same guard until the response finishes or disconnects.
        __: None = Depends(limit_concurrency, scope="request"),
        user_id: str | None = Depends(optional_authenticated_user),
    ):
        # Rely solely on DisconnectAwareResponse.listen_for_disconnect(receive)
        # to avoid concurrent waiters on the same ASGI receive() callable.
        return DisconnectAwareResponse(
            answer_events(
                get_workflow(), body.question, request.state.request_id,
                recursion_limit, user_id,
            ),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return router
