"""Stamp model turns and close tasks after their owned work has settled.

The controller must put all model calls, tool work and candidate persistence
inside the scope, either awaited directly or submitted with ``scope.spawn``.
A finalizer can persist a terminal candidate/receipt even after cancellation.
This module does not import vLLM or allocate a model.
"""

import asyncio
import re
from collections.abc import Awaitable, Callable
from copy import deepcopy
from typing import Any, TypeVar
from urllib.parse import urlsplit
from uuid import UUID, uuid4

import httpx

_T = TypeVar("_T")
_TASK_KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")


class K5TaskFinalizationError(RuntimeError):
    """Work, candidate persistence or the terminal notification failed."""

    def __init__(self, task_id: str, failures: list[BaseException]):
        super().__init__(f"Task {task_id} finalization had {len(failures)} failure(s)")
        self.task_id = task_id
        self.failures = tuple(failures)


class K5TaskClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        namespace: str | None = None,
        http_client: httpx.AsyncClient | None = None,
        timeout: float = 30.0,
    ):
        parsed = urlsplit(base_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError("base_url must be an HTTP(S) server URL")
        if parsed.query or parsed.fragment or parsed.username or parsed.password:
            raise ValueError("base_url must not contain credentials, query or fragment")
        if not isinstance(api_key, str) or not api_key.strip() or api_key == "local-runtime":
            raise ValueError("An explicit non-placeholder server API key is required")
        self.namespace = namespace or str(uuid4())
        if str(UUID(self.namespace)) != self.namespace:
            raise ValueError("namespace must be a canonical UUID")
        self.base_url = base_url.rstrip("/")
        if not self.base_url.endswith("/v1"):
            self.base_url += "/v1"
        self._headers = {
            "Authorization": f"Bearer {api_key}",
            "X-K5-Task-Namespace": self.namespace,
        }
        self._http = http_client or httpx.AsyncClient(timeout=timeout, trust_env=False)
        self._owns_http = http_client is None
        self._scopes: set[K5TaskScope] = set()

    async def __aenter__(self) -> "K5TaskClient":
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._scopes:
            raise RuntimeError("Close all task scopes before closing the client")
        if self._owns_http:
            await self._http.aclose()

    def task(
        self,
        task_key: str,
        *,
        purge: bool = False,
        finalizer: Callable[[], Awaitable[None]] | None = None,
    ) -> "K5TaskScope":
        if not isinstance(task_key, str) or not _TASK_KEY.fullmatch(task_key):
            raise ValueError("task_key must have 1–128 alphanumeric/_.- characters")
        return K5TaskScope(self, f"{self.namespace}:{task_key}", purge, finalizer)

    async def _post(self, action: str, task_id: str, **fields: Any) -> dict:
        if not task_id.startswith(self.namespace + ":"):
            raise ValueError("Task belongs to a different controller namespace")
        response = await self._http.post(
            f"{self.base_url}/k5/tasks/{action}",
            headers=self._headers,
            json={"task_id": task_id, **fields},
        )
        response.raise_for_status()
        result = response.json()
        if result.get("task_id") != task_id or not result.get("engines"):
            raise RuntimeError("Invalid task lifecycle response")
        return result

    async def terminal(self, task_id: str, *, purge: bool = False) -> dict:
        """Idempotently close a task; retry the same ID after transport failure."""
        return await self._post("terminal", task_id, purge=purge)

    async def stats(self, task_id: str) -> dict:
        return await self._post("stats", task_id)


class K5TaskScope:
    def __init__(
        self,
        client: K5TaskClient,
        task_id: str,
        purge: bool,
        finalizer: Callable[[], Awaitable[None]] | None,
    ):
        self.client = client
        self.task_id = task_id
        self.purge = purge
        self.finalizer = finalizer
        self.terminal_result: dict | None = None
        self.finalization_error: BaseException | None = None
        self._work: list[asyncio.Task] = []
        self._entered = False
        self._closing = False

    async def __aenter__(self) -> "K5TaskScope":
        if self._entered:
            raise RuntimeError("A task scope cannot be reused")
        self._entered = True
        self.client._scopes.add(self)
        return self

    def stamp(self, payload: dict) -> dict:
        """Return a model payload (or SDK extra_body) with the task identity."""
        if not self._entered or self._closing:
            raise RuntimeError("Task scope is not accepting model turns")
        result = deepcopy(payload)
        extra = result.setdefault("vllm_xargs", {})
        if not isinstance(extra, dict):
            raise ValueError("vllm_xargs must be a dictionary")
        prior = extra.get("k5_task_id")
        if prior is not None and prior != self.task_id:
            raise ValueError("Payload is already assigned to a different task")
        extra["k5_task_id"] = self.task_id
        return result

    def spawn(self, awaitable: Awaitable[_T]) -> asyncio.Task[_T]:
        """Own asynchronous model/tool/persistence work until task termination."""
        if not self._entered or self._closing:
            if asyncio.iscoroutine(awaitable):
                awaitable.close()
            raise RuntimeError("Task scope is not accepting work")

        async def run() -> _T:
            return await awaitable

        task = asyncio.create_task(run())
        self._work.append(task)
        return task

    def _cancel_owned(self) -> None:
        for task in self._work:
            # A second cancellation must not interrupt a tool's finally block.
            if not task.done() and not task.cancelling():
                task.cancel()

    async def _finish(self, cancel: bool) -> None:
        failures: list[BaseException] = []
        if cancel:
            self._cancel_owned()
        results = await asyncio.gather(*self._work, return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException) and not (
                cancel and isinstance(result, asyncio.CancelledError)
            ):
                failures.append(result)
        if self.finalizer is not None:
            try:
                await self.finalizer()
            except BaseException as error:
                failures.append(error)
        try:
            self.terminal_result = await self.client.terminal(
                self.task_id, purge=self.purge
            )
        except BaseException as error:
            failures.append(error)
        if failures:
            raise K5TaskFinalizationError(self.task_id, failures) from failures[0]

    async def __aexit__(self, exc_type: Any, exc: BaseException | None, tb: Any):
        self._closing = True
        cleanup = asyncio.create_task(self._finish(cancel=exc is not None))
        interrupted = False
        try:
            while not cleanup.done():
                try:
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError:
                    # Keep cleanup alive and wait for owned work to unwind.
                    interrupted = True
                    self._cancel_owned()
                except BaseException:
                    break
            self.finalization_error = cleanup.exception()
            if exc is not None:
                if self.finalization_error is not None:
                    exc.add_note(str(self.finalization_error))
                return False
            if interrupted:
                raise asyncio.CancelledError
            if self.finalization_error is not None:
                raise self.finalization_error
            return False
        finally:
            self.client._scopes.discard(self)
