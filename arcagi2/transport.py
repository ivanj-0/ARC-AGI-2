"""Stream one request with progress watchdogs and no hidden retries."""

from __future__ import annotations

import asyncio
import time

import openai

from arcagi2 import files


class StreamFailure(RuntimeError):
    """An explicit transport terminal, preserving known final usage."""

    def __init__(
        self,
        reason,
        usage=None,
        retryable=False,
        received_chunks=0,
        dispatched=None,
    ):
        super().__init__(reason)
        self.usage = usage
        self.retryable = retryable
        self.received_chunks = received_chunks
        self.dispatched = dispatched


def progress_deadline(started, last_progress, limits, deadline):
    """Empty SSE events never extend the meaningful-progress allowance."""
    due = [
        (deadline, "global_cutoff"),
        (started + limits.request_seconds, "request_emergency_breaker"),
        (
            (last_progress + limits.idle_progress_seconds)
            if last_progress is not None
            else (started + limits.first_progress_seconds),
            "idle_progress_timeout"
            if last_progress is not None
            else "first_progress_timeout",
        ),
    ]
    return min(due)


def meaningful(delta):
    """Only new model text or tool arguments/names count as progress."""
    if any(delta.get(k) for k in ("content", "reasoning", "reasoning_content")):
        return True
    return any(
        item.get("function", {}).get("name")
        or item.get("function", {}).get("arguments")
        for item in delta.get("tool_calls", [])
    )


async def stream_request(
    endpoint, key, request, request_id, journal, limits, deadline
):
    """Return a complete message, or a typed failure with a durable terminal."""
    started = time.monotonic()
    last_progress = None
    message = {"role": "assistant", "content": ""}
    calls = {}
    finish = usage = error = None
    received_chunks = 0
    try:
        async with openai.AsyncOpenAI(
            base_url=endpoint,
            api_key=key,
            max_retries=0,
            timeout=max(0.01, deadline - started),
        ) as sdk:
            due, reason = progress_deadline(
                started, last_progress, limits, deadline
            )
            try:
                stream = await asyncio.wait_for(
                    sdk.chat.completions.create(**request),
                    max(0.001, due - time.monotonic()),
                )
            except TimeoutError as exc:
                raise StreamFailure(reason, usage) from exc
            async with stream:
                while True:
                    due, reason = progress_deadline(
                        started, last_progress, limits, deadline
                    )
                    try:
                        chunk = await asyncio.wait_for(
                            stream.__anext__(),
                            max(0.001, due - time.monotonic()),
                        )
                    except StopAsyncIteration:
                        break
                    except TimeoutError as exc:
                        raise StreamFailure(reason, usage) from exc
                    raw = chunk.model_dump(exclude_none=True)
                    received_chunks += 1
                    now = time.monotonic()
                    if now >= due:
                        raise StreamFailure(reason, usage)
                    files.append_jsonl(
                        journal / "chunks.jsonl",
                        {
                            "request_id": request_id,
                            "chunk": raw,
                            "received_unix": time.time(),
                            "received_monotonic": now,
                        },
                    )
                    if raw.get("usage") is not None:
                        usage = raw["usage"]
                    choice = (raw.get("choices") or [{}])[0]
                    delta = choice.get("delta") or {}
                    if meaningful(delta):
                        last_progress = now
                    for name in ("content", "reasoning_content", "reasoning"):
                        if isinstance(delta.get(name), str):
                            message[name] = message.get(name, "") + delta[name]
                    for item in delta.get("tool_calls", []):
                        call = calls.setdefault(
                            item["index"],
                            {
                                "id": "",
                                "type": "function",
                                "function": {"name": "", "arguments": ""},
                            },
                        )
                        call["id"] += item.get("id", "")
                        function = item.get("function", {})
                        for name in ("name", "arguments"):
                            call["function"][name] += function.get(name, "")
                    finish = choice.get("finish_reason") or finish
        if finish is None:
            raise StreamFailure("incomplete_stream", usage)
        if calls:
            message["tool_calls"] = [calls[i] for i in sorted(calls)]
        return message, usage, finish
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
        if isinstance(exc, StreamFailure):
            raise
        if isinstance(exc, Exception):
            # Only explicit rate rejection or a pre-connection failure is safe.
            import httpx

            safe = (
                (
                    isinstance(exc, openai.RateLimitError)
                    or (
                        isinstance(exc, openai.APIConnectionError)
                        and isinstance(
                            exc.__cause__,
                            (httpx.ConnectError, httpx.ConnectTimeout),
                        )
                    )
                )
                and received_chunks == 0
                and usage is None
            )
            raise StreamFailure(
                error, usage, retryable=safe, received_chunks=received_chunks
            ) from exc
        raise
    finally:
        files.append_jsonl(
            journal / "terminal.jsonl",
            {
                "request_id": request_id,
                "finish_reason": finish,
                "message": message,
                "partial_tool_calls": list(calls.values()),
                "reported_usage": usage,
                "error": error,
                "complete": finish is not None and error is None,
                "received_chunks": received_chunks,
                "seconds": time.monotonic() - started,
                "received_unix": time.time(),
            },
        )
