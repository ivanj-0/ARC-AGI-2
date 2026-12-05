"""Feed a configurable worker pool and checkpoint selected predictions."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import math
import pathlib
import time

import httpx

from arcagi2 import attempt, config, files, selection, submission
from arcagi2.memory_guard import MemoryGuard, parse_metrics
from arcagi2.task_cache import TaskCacheCoordinator, settle_cleanup


def admission_metrics(text: str) -> dict:
    """Require observed finite vLLM series; absence never means zero load."""
    names = {
        "preemptions": "vllm:num_preemptions_total",
        "waiting": "vllm:num_requests_waiting",
        "cache": "vllm:kv_cache_usage_perc",
        "tokens": "vllm:generation_tokens_total",
    }
    result = {}
    for key, name in names.items():
        values = []
        for line in text.splitlines():
            if not line or line.startswith("#"):
                continue
            fields = line.split()
            if fields[0].split("{", 1)[0] == name:
                value = float(fields[1])
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"invalid admission metric: {name}")
                values.append(value)
        if not values:
            raise ValueError(f"missing admission metric: {name}")
        result[key] = sum(values)
    return result


def pacer_cap(
    steps: tuple[int, ...],
    use: float,
    rate: float,
    seconds_left: float,
    committed: float,
    remaining: int,
) -> int:
    """Pick the largest cap whose expected work fits the measured rate.

    Args:
        steps: Decreasing output caps; the first is the full allowance.
        use: Expected fraction of its cap a task generates.
        rate: Measured server generation rate in tokens per second.
        seconds_left: Time until the pace deadline minus its margin.
        committed: Expected remaining output of attempts already running.
        remaining: Tasks not yet started, including the one being admitted.
    """
    budget = rate * max(0.0, seconds_left)
    for cap in steps:
        if committed + remaining * use * cap <= budget:
            return cap
    return steps[-1]


def retry_cap(
    steps: tuple[int, ...],
    use: float,
    rate: float,
    seconds_left: float,
    running: int,
    tokens_left: float | None = None,
) -> int | None:
    """Largest cap one more session can finish in time; None if none fits.

    A tail retry shares the server with every running attempt, so it gets
    an equal share of the measured rate, not the whole of it. With a run
    token budget, the cap must also fit in the tokens left.
    """
    share = rate / max(1, running + 1)
    for cap in steps:
        if use * cap <= share * max(0.0, seconds_left) and (
            tokens_left is None or cap <= tokens_left
        ):
            return cap
    return None


RETRY_GROUP = 10**9
RETRY_TOKEN_SPAN = 10**6


def retry_priority(rank: int, first: int | None, order: int, tasks: int,
                   latest_first: bool) -> int:
    """Queue priority of a retry (lower runs first), after all first attempts.

    Groups run in rank order. Inside a solved group (first is a token count)
    with latest_first, the task whose first passing program came latest runs
    first: it is the least certain answer. Otherwise task order.
    """
    if first is None or not latest_first:
        return rank * RETRY_GROUP + order
    late = RETRY_TOKEN_SPAN - 1 - min(max(first, 0), RETRY_TOKEN_SPAN - 1)
    return rank * RETRY_GROUP + late * tasks + order


class Scheduler:
    """Keep generation, selection, and the Kaggle output writer separate."""

    def __init__(
        self,
        tasks: dict,
        settings: config.Config,
        root: pathlib.Path,
        output: pathlib.Path,
        *,
        nsjail: pathlib.Path,
        runtime: pathlib.Path,
        deadline: float,
        pace_deadline: float | None = None,
        runner=attempt.run_attempt,
    ):
        if not settings.endpoints:
            raise ValueError("scheduler needs at least one model endpoint")
        self.tasks = tasks
        self.settings = settings
        self.root = root
        self.output = output
        self.nsjail = nsjail
        self.runtime = runtime
        self.deadline = deadline
        # A test window may stop early while pacing as in the full run.
        self.pace_deadline = pace_deadline or deadline
        self.solve_started = time.monotonic()
        self.tokens_at_start = None
        self.runner = runner
        self.root.mkdir(parents=True, exist_ok=False)
        self.task_cache = TaskCacheCoordinator.from_env(settings, self.root)
        self.selected = {}
        self.completed = 0
        self.attempts = 0
        self.errors = 0
        self.queue = asyncio.PriorityQueue()
        self.task_order = {task_id: i for i, task_id in enumerate(tasks)}
        self.terminals = {task_id: [] for task_id in tasks}
        self.elapsed = {task_id: 0.0 for task_id in tasks}
        self.active = {}
        self.pass_number = 0
        # First attempts still queued: the pacer plans only for these, so
        # optional tail retries never lower a first attempt's cap.
        self.first_queued = 0
        self.retries = {"queued": 0, "started": 0, "finished": 0, "skipped": 0}
        self.allowed_workers = (
            settings.admission_levels or (settings.workers,)
        )[0]
        self.ramp_baseline = (time.monotonic(), 0, None)
        self.last_ramp = 0.0
        self.previous_preemptions = None
        self.memory = (
            MemoryGuard(settings, root)
            if settings.memory_guard and settings.memory_pool_tokens > 0
            else None
        )
        files.append_jsonl(
            self.root / "events.jsonl",
            {
                "event": "memory_guard",
                "enabled": self.memory is not None,
                "pool_tokens": settings.memory_pool_tokens,
                "requested": settings.memory_guard,
            },
        )
        self._save()

    def _save(self) -> None:
        predictions, provenance = submission.build(
            self.tasks,
            self.selected,
            duplicate_single=self.settings.duplicate_single_prediction,
        )
        ledgers = {
            p.parent.name: json.loads(p.read_text())
            for p in (self.root / "tasks").glob("*/tokens.json")
        }
        retry_ledgers = {
            p.parent.name: json.loads(p.read_text())
            for p in (self.root / "tasks").glob("*/tokens_retry.json")
        }
        files.commit_generation(
            self.root,
            {
                "submission": predictions,
                "provenance": provenance,
                "selected": self.selected,
                "terminal_attempts": self.terminals,
                "token_ledgers": ledgers,
                "retry_token_ledgers": retry_ledgers,
            },
            self.output,
        )
        files.atomic_json(
            self.root / "progress.json",
            {
                "observed_at_unix": time.time(),
                "pass": self.pass_number,
                "allowed_workers": self.allowed_workers,
                "active": self.active,
                "first_attempts_finished": self.completed,
                "attempts_finished": self.attempts,
                "queued_in_pass": self.queue.qsize(),
                "tail_retries": self.retries,
            },
        )

    def _publish(self, task_id: str, directory: pathlib.Path) -> None:
        candidates = []
        for path in sorted(
            directory.glob("attempt_*/candidates.json"),
            key=lambda p: int(p.parent.name.split("_")[-1]),
        ):
            for record in json.loads(path.read_text()):
                record["file"] = str(
                    path.parent.relative_to(directory) / record["file"]
                )
                candidates.append(record)
        self.selected[task_id] = selection.select(
            self.tasks[task_id], candidates
        )
        files.atomic_json(directory / "selected.json", self.selected[task_id])
        self._save()

    async def _worker(self, index: int) -> None:
        endpoint = self.settings.endpoints[index % len(self.settings.endpoints)]
        while time.monotonic() < self.deadline:
            while index >= self.allowed_workers:
                if time.monotonic() >= self.deadline:
                    return
                await asyncio.sleep(0.2)
            number, _, task_id = await self.queue.get()
            retry = number > self.settings.attempts_per_task
            if number == 1:
                self.first_queued -= 1
            if number > self.pass_number:
                self.pass_number = number
                files.append_jsonl(
                    self.root / "events.jsonl",
                    {
                        "event": "pass_started",
                        "attempt": number,
                        "unix": time.time(),
                    },
                )
            directory = self.root / "tasks" / task_id
            directory.mkdir(parents=True, exist_ok=True)
            started = time.monotonic()
            if (
                self.settings.limits.attempt_seconds is None
                and self.deadline - started < 60
            ):
                files.append_jsonl(
                    self.root / "events.jsonl",
                    {
                        "event": "admission_skipped",
                        "task_id": task_id,
                        "attempt": number,
                        "reason": "global_cleanup_boundary",
                    },
                )
                self.queue.task_done()
                return
            remaining = (
                self.settings.limits.task_seconds - self.elapsed[task_id]
                if self.settings.limits.task_seconds is not None
                else self.deadline - started
            )
            if remaining <= 0:
                self.queue.task_done()
                continue
            one_deadline = min(
                self.deadline,
                started + remaining,
                started + self.settings.limits.attempt_seconds
                if self.settings.limits.attempt_seconds is not None
                else self.deadline,
            )
            claimed = False
            if self.memory is not None:
                claimed = await self._memory_start_gate(task_id, number)
            settings = self.settings
            if retry:
                cap = await self._retry_cap(endpoint, task_id)
                if cap is None:
                    self.retries["skipped"] += 1
                    if claimed:
                        self.memory.settle_claim()
                    self.queue.task_done()
                    continue
            elif settings.pacer_steps:
                cap = await self._paced_cap(endpoint, task_id)
            if settings.pacer_steps:
                settings = dataclasses.replace(
                    settings,
                    pacer_steps=(),
                    tail_retries=False,
                    limits=dataclasses.replace(
                        settings.limits,
                        output_tokens_per_attempt=cap,
                        output_tokens_per_task=cap,
                    ),
                )
            # A retry has its own token ledger (a ledger's cap is fixed when
            # it is created) and its own cache identity, so releasing the
            # first attempt's checkpoints cannot touch it.
            ledger = directory / ("tokens_retry.json" if retry else "tokens.json")
            cache_key = f"{task_id}.retry" if retry else task_id
            if self.task_cache is not None:
                settings = self.task_cache.settings_for(
                    cache_key, endpoint, settings, receipt=task_id
                )
            if retry:
                self.retries["started"] += 1
            self.active[task_id] = {
                "worker": index,
                "attempt": number,
                "output_cap": settings.limits.output_tokens_per_attempt,
                "ledger": str(ledger),
                "started": time.monotonic(),
            }
            if claimed:
                self.memory.settle_claim()
            files.append_jsonl(
                self.root / "events.jsonl",
                {
                    "event": "attempt_started",
                    "unix": time.time(),
                    "task_id": task_id,
                    "attempt": number,
                    "worker": index,
                    "output_cap": settings.limits.output_tokens_per_attempt,
                },
            )
            self._save()
            finished = False
            try:
                running = asyncio.create_task(
                    self.runner(
                        self.tasks[task_id],
                        number,
                        endpoint,
                        directory / f"attempt_{number}",
                        settings,
                        nsjail=self.nsjail,
                        runtime=self.runtime,
                        ledger=ledger,
                        deadline=one_deadline,
                    )
                )
                signature = None
                try:
                    while not running.done():
                        await asyncio.wait({running}, timeout=2)
                        paths = sorted(
                            directory.glob("attempt_*/candidates.json")
                        )
                        changed = tuple(
                            (str(p), p.stat().st_mtime_ns) for p in paths
                        )
                        if changed != signature and paths:
                            self._publish(task_id, directory)
                            signature = changed
                    result = await running
                finally:
                    if not running.done():
                        running.cancel()
                        drained = asyncio.gather(running, return_exceptions=True)
                        if self.task_cache is not None:
                            await settle_cleanup(drained)
                        else:
                            await drained
                self.terminals[task_id].append(result)
                if retry:
                    self.retries["finished"] += 1
                else:
                    self.attempts += 1
                self.errors += bool(result.get("error"))
                finished = True
                if number == 1:
                    self.completed += 1
                if self.settings.admission_levels:
                    await self._review_admission(endpoint)
                files.append_jsonl(
                    self.root / "events.jsonl",
                    {
                        "event": "attempt_finished",
                        "unix": time.time(),
                        "task_id": task_id,
                        "attempt": number,
                        "worker": index,
                        "result": result,
                    },
                )
            finally:
                self.elapsed[task_id] += time.monotonic() - started
                self.active.pop(task_id, None)
                if self.memory is not None:
                    self.memory.forget(task_id)
                self._publish(task_id, directory)
                files.atomic_json(
                    directory / "task.json",
                    {
                        "task_id": task_id,
                        "attempts_finished": self.terminals[task_id],
                        "attempts_requested": self.settings.attempts_per_task,
                        "active_seconds": self.elapsed[task_id],
                    },
                )
                if finished and number < self.settings.attempts_per_task:
                    self.queue.put_nowait(
                        (number + 1, self.task_order[task_id], task_id)
                    )
                else:
                    if self.task_cache is not None:
                        await self.task_cache.finish(cache_key)
                    ranked = (
                        self._retry_rank(task_id, number, result)
                        if finished
                        else None
                    )
                    if ranked is not None:
                        # Attempt 2 sorts after every first attempt; then by
                        # retry group, then (retry_all) latest first passing
                        # program, then task order.
                        rank, first = ranked
                        self.retries["queued"] += 1
                        self.queue.put_nowait(
                            (
                                number + 1,
                                retry_priority(
                                    rank, first, self.task_order[task_id],
                                    len(self.tasks), self.settings.retry_all,
                                ),
                                task_id,
                            )
                        )
                self.queue.task_done()

    def _retry_rank(self, task_id: str, number: int, result: dict):
        """(group, first passing tokens) for a finished first attempt, or None.

        0: no demo-passing candidate. 1: first passing candidate after
        continue_after tokens. 2: after retry_solved_after tokens. 3
        (retry_all only): earlier solved tasks. Without retry_all, earlier
        solved tasks keep their answers and are not retried.
        """
        if not self.settings.tail_retries or number != 1:
            return None
        if result.get("exit_status") == "GlobalCutoff":
            return None
        directory = self.root / "tasks" / task_id
        first = None
        for path in directory.glob("attempt_*/candidates.json"):
            for record in json.loads(path.read_text()):
                if selection.demos_pass(record, self.tasks[task_id]):
                    tokens = record.get("output_tokens")
                    if tokens is None:
                        return None
                    first = tokens if first is None else min(first, tokens)
        if first is None:
            return 0, None
        if self.settings.continue_after and first > self.settings.continue_after:
            return 1, first
        if self.settings.retry_solved_after and (
            first > self.settings.retry_solved_after
        ):
            return 2, first
        if self.settings.retry_all:
            return 3, first
        return None

    async def _retry_cap(self, endpoint: str, task_id: str) -> int | None:
        """A tail retry's cap, or None when it could not finish in time."""
        now = time.monotonic()
        seconds_left = (
            self.pace_deadline - self.settings.pacer_margin_seconds - now
        )
        record = {
            "event": "tail_retry",
            "unix": time.time(),
            "task_id": task_id,
            "seconds_left": round(seconds_left),
            "running": len(self.active),
        }
        cap = None
        if seconds_left >= self.settings.tail_retry_min_seconds:
            tokens = await self._engine_tokens(endpoint)
            elapsed = now - self.solve_started
            if (
                tokens is not None
                and self.tokens_at_start is not None
                and elapsed > 0
            ):
                generated = tokens - self.tokens_at_start
                rate = generated / elapsed
                cap = retry_cap(
                    self.settings.pacer_steps,
                    self.settings.pacer_use,
                    rate,
                    seconds_left,
                    len(self.active),
                    self.settings.run_output_tokens - generated
                    if self.settings.run_output_tokens
                    else None,
                )
                record.update(rate=round(rate, 1), generated=round(generated))
                if cap is None:
                    record["reason"] = "no_cap_fits"
            else:
                record["reason"] = "rate_unobserved"
        else:
            record["reason"] = "too_close_to_pace_deadline"
        record["cap"] = cap
        files.append_jsonl(self.root / "events.jsonl", record)
        return cap

    async def _engine_tokens(self, endpoint: str) -> float | None:
        """Read the server's generated-token counter; None if unobservable."""
        try:
            async with httpx.AsyncClient(timeout=3, trust_env=False) as client:
                response = await client.get(
                    endpoint.removesuffix("/v1").rstrip("/") + "/metrics"
                )
                response.raise_for_status()
            return admission_metrics(response.text)["tokens"]
        except (httpx.HTTPError, ValueError):
            return None

    async def _paced_cap(self, endpoint: str, task_id: str) -> int:
        """Choose this attempt's output cap from the observed server rate."""
        steps = self.settings.pacer_steps
        now = time.monotonic()
        elapsed = now - self.solve_started
        record = {"event": "pacer", "unix": time.time(), "task_id": task_id}
        cap = steps[0]
        # The first ten minutes admit at the full cap while the rate settles.
        tokens = await self._engine_tokens(endpoint) if elapsed >= 600 else None
        if tokens is not None and self.tokens_at_start is not None:
            rate = (tokens - self.tokens_at_start) / elapsed
            committed = 0.0
            for active_id, row in self.active.items():
                ledger = pathlib.Path(
                    row.get("ledger")
                    or self.root / "tasks" / active_id / "tokens.json"
                )
                used = (
                    sum(
                        r["output_tokens"]
                        for r in json.loads(ledger.read_text())[
                            "requests"
                        ].values()
                    )
                    if ledger.exists()
                    else 0
                )
                committed += max(
                    0.0, self.settings.pacer_use * row["output_cap"] - used
                )
            remaining = (
                self.first_queued + 1
                if self.settings.tail_retries
                else self.queue.qsize() + 1
            )
            seconds_left = (
                self.pace_deadline - self.settings.pacer_margin_seconds - now
            )
            cap = pacer_cap(
                steps,
                self.settings.pacer_use,
                rate,
                seconds_left,
                committed,
                remaining,
            )
            record.update(
                rate=round(rate, 1),
                committed=round(committed),
                remaining=remaining,
                seconds_left=round(seconds_left),
            )
        record["cap"] = cap
        files.append_jsonl(self.root / "events.jsonl", record)
        return cap

    async def _memory_start_gate(self, task_id: str, number: int) -> bool:
        """Wait until the task fits in KV memory, then claim its start."""
        waited_from = None
        reason = ""
        while True:
            ok, reason = self.memory.try_claim(self.active)
            if ok or time.monotonic() >= self.deadline - 90:
                if not ok:              # end of run: waiting gains nothing
                    self.memory.claims += 1
                break
            if waited_from is None:
                waited_from = time.monotonic()
                self.memory.counters["start_waits"] += 1
                files.append_jsonl(
                    self.root / "events.jsonl",
                    {"event": "memory_start_wait", "unix": time.time(),
                     "task_id": task_id, "attempt": number, "reason": reason},
                )
            await asyncio.sleep(5)
        if waited_from is not None:
            files.append_jsonl(
                self.root / "events.jsonl",
                {"event": "memory_start_go", "unix": time.time(),
                 "task_id": task_id, "attempt": number,
                 "waited_s": round(time.monotonic() - waited_from, 1),
                 "reason": reason},
            )
        return True

    async def _memory_loop(self, endpoint: str) -> None:
        """Observe server cache health and pause/resume tasks."""
        url = endpoint.removesuffix("/v1").rstrip("/") + "/metrics"
        failures = 0
        while True:
            try:
                async with httpx.AsyncClient(timeout=3, trust_env=False) as c:
                    response = await c.get(url)
                    response.raise_for_status()
                self.memory.observe(parse_metrics(response.text))
                failures = 0
            except (httpx.HTTPError, ValueError) as exc:
                failures += 1
                if failures in (1, 10, 100):
                    files.append_jsonl(
                        self.root / "events.jsonl",
                        {"event": "memory_metrics_error", "unix": time.time(),
                         "error": repr(exc)[:200], "failures": failures},
                    )
            for event in self.memory.review(self.active):
                event["unix"] = time.time()
                files.append_jsonl(self.root / "events.jsonl", event)
            await asyncio.sleep(self.settings.memory_review_seconds)

    async def _review_admission(self, endpoint):
        """Change future admissions only after an observable resource check."""
        from arcagi2.telemetry import gpu_sample

        if self.completed < 8 or time.monotonic() - self.last_ramp < 120:
            return
        try:
            async with httpx.AsyncClient(timeout=3, trust_env=False) as client:
                response = await client.get(
                    endpoint.removesuffix("/v1").rstrip("/") + "/metrics"
                )
                response.raise_for_status()
            metrics = admission_metrics(response.text)
            preemptions = metrics["preemptions"]
            waiting = metrics["waiting"]
            cache = metrics["cache"]
            tokens = metrics["tokens"]
            hardware = gpu_sample()
            headroom = min(
                float(row.split(",")[3]) - float(row.split(",")[2])
                for row in hardware.get("lines", [])
            )
            complete_tokens = 0
            for path in (self.root / "tasks").glob("*/tokens.json"):
                complete_tokens += sum(
                    r["output_tokens"]
                    for r in json.loads(path.read_text())["requests"].values()
                    if r["status"] == "reported"
                    and r.get("completed_response", True)
                )
            now = time.monotonic()
            rate = None
            if self.ramp_baseline:
                before_time, before_tokens, before_rate = self.ramp_baseline
                rate = (complete_tokens - before_tokens) / (now - before_time)
                lower_rate = (
                    before_rate is not None and rate < before_rate * 0.85
                )
            else:
                lower_rate = False
            previous = self.allowed_workers
            preemption_delta = (
                preemptions - self.previous_preemptions
                if self.previous_preemptions is not None
                else preemptions
            )
            self.previous_preemptions = preemptions
            if (
                waiting > 0
                or cache > 0.85
                # A reset is uncertain; hold this interval, then recover.
                or preemption_delta != 0
                or headroom < 768
                or lower_rate
            ):
                self.allowed_workers = self.settings.admission_levels[0]
            elif headroom >= 768:
                levels = self.settings.admission_levels
                self.allowed_workers = levels[
                    min(levels.index(previous) + 1, len(levels) - 1)
                ]
            self.last_ramp = now
            self.ramp_baseline = (now, complete_tokens, rate)
            files.append_jsonl(
                self.root / "ADMISSION.jsonl",
                {
                    "unix": time.time(),
                    "previous": previous,
                    "chosen": self.allowed_workers,
                    "waiting": waiting,
                    "kv_usage": cache,
                    "preemptions": preemptions,
                    "preemption_delta": preemption_delta,
                    "minimum_free_mib": headroom,
                    "complete_rate": rate,
                    "engine_tokens": tokens,
                    "completed_tokens": complete_tokens,
                },
            )
        except (httpx.HTTPError, ValueError, IndexError) as exc:
            files.append_jsonl(
                self.root / "ADMISSION.jsonl",
                {
                    "error": str(exc),
                    "chosen": self.allowed_workers,
                },
            )

    async def run(self) -> dict:
        """Prioritize first attempts and fill idle workers with ready work."""
        workers = []
        joined = None
        memory_loop = None
        if self.settings.pacer_steps:
            self.solve_started = time.monotonic()
            self.tokens_at_start = await self._engine_tokens(
                self.settings.endpoints[0]
            )
        try:
            if self.task_cache is not None:
                await self.task_cache.preflight()
            for task_id in self.tasks:
                self.queue.put_nowait((1, self.task_order[task_id], task_id))
                self.first_queued += 1
            workers = [
                asyncio.create_task(self._worker(index))
                for index in range(self.settings.workers)
            ]
            if self.memory is not None:
                memory_loop = asyncio.create_task(
                    self._memory_loop(self.settings.endpoints[0])
                )
            joined = asyncio.create_task(self.queue.join())
            waiting = set(workers)
            while waiting and not joined.done():
                done, _ = await asyncio.wait(
                    waiting | {joined},
                    timeout=max(0, self.deadline - time.monotonic()),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if not done:
                    break
                for future in done - {joined}:
                    waiting.remove(future)
                    await future
        finally:
            async def cleanup():
                if memory_loop is not None:
                    memory_loop.cancel()
                    await asyncio.gather(memory_loop, return_exceptions=True)
                    self.memory.release_all()
                    self.memory.snapshot(self.active)
                if joined is not None:
                    joined.cancel()
                    await asyncio.gather(joined, return_exceptions=True)
                for worker in workers:
                    if not worker.done():
                        worker.cancel()
                outcomes = await asyncio.gather(*workers, return_exceptions=True)
                try:
                    self._save()
                finally:
                    if self.task_cache is not None:
                        await self.task_cache.finalize()
                errors = [v for v in outcomes if isinstance(v, Exception)]
                if errors:
                    raise ExceptionGroup("worker failure", errors)

            if self.task_cache is not None:
                await settle_cleanup(cleanup())
            else:
                await cleanup()
        result = {
            "tasks_total": len(self.tasks),
            "tasks_processed": self.completed,
            "attempts_finished": self.attempts,
            "attempt_errors": self.errors,
            "workers": self.settings.workers,
            "attempts_per_task": self.settings.attempts_per_task,
            "status": "complete"
            if self.completed == len(self.tasks)
            and self.attempts
            == len(self.tasks) * self.settings.attempts_per_task
            else "partial",
        }
        provenance = json.loads((self.root / "provenance.json").read_text())
        model_positions = sum(
            any(
                slot.get("source")
                in {
                    "model_candidate_fresh_audited",
                    "model_candidate_partial_demo",
                }
                for slot in row.values()
            )
            for rows in provenance.values()
            for row in rows
        )
        terminals = [r for rows in self.terminals.values() for r in rows]
        ledger_rows = [
            r
            for p in (self.root / "tasks").glob("*/tokens.json")
            for r in json.loads(p.read_text())["requests"].values()
        ]
        result.update(
            schema_valid=True,
            model_candidate_qualification=model_positions > 0,
            model_derived_output_positions=model_positions,
            no_eligible_candidate_reason=None
            if model_positions
            else "no_eligible_candidates",
            actual_concurrency=self.allowed_workers,
            memory_guard=None if self.memory is None else dict(
                self.memory.counters, pool_tokens=self.memory.pool
            ),
            token_exhaustion_terminals=sum(
                r.get("exit_status") == "GeneratedTokenExhaustion"
                for r in terminals
            ),
            known_completed_output_tokens=sum(
                r["output_tokens"]
                for r in ledger_rows
                if r["status"] == "reported"
                and r.get("completed_response", True)
            ),
            unknown_requests=sum(r["status"] == "unknown" for r in ledger_rows),
            tail_retries=self.retries,
            tail_retry_output_tokens=sum(
                r["output_tokens"]
                for p in (self.root / "tasks").glob("*/tokens_retry.json")
                for r in json.loads(p.read_text())["requests"].values()
                if r["status"] == "reported"
            ),
        )
        if self.task_cache is not None:
            result["k5_terminal_events_acknowledged"] = (
                self.task_cache.cleanup_complete
            )
        files.atomic_json(self.root / "COVERAGE.json", result)
        files.atomic_json(self.root / "summary.json", result)
        return result
