"""Opt-in native K5 task ownership for the exact ARC scheduler parent."""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import os
import pathlib
from collections import defaultdict
from uuid import uuid4

from arcagi2 import config, files
from arcagi2.k5_task_client import K5TaskClient
from arcagi2.credentials import resolve_api_key


async def settle_cleanup(awaitable):
    """Finish cleanup under repeated cancellation, then propagate cancellation."""

    async def wait():
        return await awaitable

    task = asyncio.create_task(wait())
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
        except BaseException:
            break
    result = task.result()
    if cancelled:
        raise asyncio.CancelledError
    return result


class TaskCacheCoordinator:
    def __init__(self, settings: config.Config, root: pathlib.Path):
        key_name = settings.model.api_key_env
        api_key = resolve_api_key(key_name, require_authenticated=True)
        self.root = root
        self.namespace = str(uuid4())
        self.purge = os.environ.get("ARC2_K5_TASK_PURGE") == "1"
        self.clients = {
            endpoint: K5TaskClient(
                endpoint, api_key, namespace=self.namespace, timeout=10.0
            )
            for endpoint in set(settings.endpoints)
        }
        self.endpoints: dict[str, set[str]] = defaultdict(set)
        # Cache identity -> ARC task folder for its receipt (retries differ).
        self.receipts: dict[str, str] = {}
        self.results: dict[str, dict] = defaultdict(dict)
        self.failures: dict[str, dict] = defaultdict(dict)
        self.cleanup_complete = False
        files.atomic_json(
            root / "k5_task_namespace.json",
            {"namespace": self.namespace, "purge": self.purge},
        )

    @classmethod
    def from_env(cls, settings: config.Config, root: pathlib.Path):
        if os.environ.get("ARC2_K5_TASK_LIFECYCLE") != "1":
            return None
        return cls(settings, root)

    async def preflight(self) -> None:
        # Stats does not register a task or allocate GPU blocks.
        outcomes = await asyncio.gather(
            *(
                client.stats(self.namespace + ":capability-check")
                for client in self.clients.values()
            ),
            return_exceptions=True,
        )
        errors = [value for value in outcomes if isinstance(value, BaseException)]
        if errors:
            raise BaseExceptionGroup("K5 task lifecycle preflight failed", errors)

    def settings_for(
        self,
        task_id: str,
        endpoint: str,
        settings: config.Config,
        *,
        receipt: str | None = None,
    ) -> config.Config:
        # Construction validates the task key, without entering a scope or
        # making a request. All attempts of an ARC task share one identity.
        identity = self.clients[endpoint].task(task_id).task_id
        options = copy.deepcopy(settings.model.options)
        xargs = options.setdefault("extra_body", {}).setdefault("vllm_xargs", {})
        if not isinstance(xargs, dict):
            raise ValueError("vllm_xargs must be a dictionary")
        if xargs.get("k5_task_id", identity) != identity:
            raise ValueError("A configured k5_task_id would merge different ARC tasks")
        xargs["k5_task_id"] = identity
        self.endpoints[task_id].add(endpoint)
        self.receipts[task_id] = receipt or task_id
        return dataclasses.replace(
            settings, model=dataclasses.replace(settings.model, options=options)
        )

    async def finish(self, task_id: str) -> None:
        async def notify():
            for endpoint in sorted(self.endpoints[task_id]):
                if endpoint in self.results[task_id]:
                    continue
                try:
                    result = await self.clients[endpoint].terminal(
                        self.namespace + ":" + task_id, purge=self.purge
                    )
                    self.results[task_id][endpoint] = result
                    self.failures[task_id].pop(endpoint, None)
                except Exception as error:
                    self.failures[task_id][endpoint] = {
                        "error_type": type(error).__name__,
                        "error": str(error),
                        "retry_same_task_id": True,
                    }
            folder = self.receipts.get(task_id, task_id)
            name = (
                "k5_task_terminal.json"
                if folder == task_id
                else f"k5_task_terminal_{task_id.removeprefix(folder + '.')}.json"
            )
            files.atomic_json(
                self.root / "tasks" / folder / name,
                {
                    "task_id": self.namespace + ":" + task_id,
                    "purge": self.purge,
                    "engines_by_endpoint": self.results[task_id],
                    "unacknowledged_endpoints": self.failures[task_id],
                },
            )

        await settle_cleanup(notify())

    async def finalize(self) -> None:
        async def cleanup():
            try:
                # Also close tasks waiting for a later attempt at the deadline.
                outcomes = await asyncio.gather(
                    *(self.finish(t) for t in self.endpoints), return_exceptions=True
                )
                errors = [v for v in outcomes if isinstance(v, BaseException)]
                self.cleanup_complete = all(
                    endpoints <= self.results[task_id].keys()
                    for task_id, endpoints in self.endpoints.items()
                )
                files.atomic_json(
                    self.root / "k5_task_cleanup.json",
                    {
                        "namespace": self.namespace,
                        "terminal_events_acknowledged": self.cleanup_complete,
                        "tasks_started": len(self.endpoints),
                        "unacknowledged": {
                            task_id: failures
                            for task_id, failures in self.failures.items()
                            if failures
                        },
                        "receipt_errors": [
                            {"error_type": type(error).__name__, "error": str(error)}
                            for error in errors
                        ],
                    },
                )
                if errors:
                    raise BaseExceptionGroup(
                        "K5 task receipt persistence failed", errors
                    )
            finally:
                await asyncio.gather(*(c.aclose() for c in self.clients.values()))

        await settle_cleanup(cleanup())
