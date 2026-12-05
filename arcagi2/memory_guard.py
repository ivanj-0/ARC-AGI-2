"""Keep live conversations within the server's KV memory.

The 2026-11-01 V6 run had 48 tasks whose contexts kept growing (256K
context). Once their total passed what the KV pool can hold, the server
evicted cached history between calls, every follow-up re-read its whole
conversation, the windowed prefix hit fell from 90% to 20% and generation
fell from ~600 to ~130 tok/s. vLLM reported no preemptions: eviction of
cached history is invisible except as cache misses.

Three gates, all on the harness side:

1. Start gate: start a task only if the projected live context of running
   tasks plus a reserve for the new one fits under `start_frac` of the pool.
2. Overflow valve: if running tasks outgrow `pause_frac` of the pool, pause
   the newest-started task (its next model call waits on a pause file).
   A paused task's cache is expected to be evicted, so it no longer counts
   as live; it resumes, oldest first, once it fits under `resume_frac`.
3. Server guard: from /metrics counters, a windowed prefix hit below
   `hit_floor` (or KV use above `kv_ceiling`) blocks new starts; below
   `hit_panic` one more newest task is paused per `panic_interval` seconds.

Projected live context of a task = min(context cap, last call's prompt +
output + reserve), read from the attempt's own token ledger.
"""

from __future__ import annotations

import json
import math
import pathlib
import time
from collections import deque

from arcagi2 import files

PAUSE_FILE = "MEMORY_PAUSE"

METRICS = {
    "queries": "vllm:prefix_cache_queries_total",
    "hits": "vllm:prefix_cache_hits_total",
    "kv": "vllm:kv_cache_usage_perc",
    # Host-RAM offload restores: the prefix is not re-read, so it counts as a hit.
    "ext_hits": "vllm:external_prefix_cache_hits_total",
}


def parse_metrics(text: str) -> dict:
    """Sum the guard's series; a missing series is absent, never zero."""
    out = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        base = fields[0].split("{", 1)[0]
        for key, name in METRICS.items():
            if base == name:
                value = float(fields[1])
                if math.isfinite(value) and value >= 0:
                    out[key] = out.get(key, 0.0) + value
    if "hits" in out and "ext_hits" in out:
        out["hits"] += out.pop("ext_hits")
    if "kv" in out:  # one series per engine; report the worst, not the sum
        values = [
            float(l.split()[1]) for l in text.splitlines()
            if l.split("{", 1)[0].split(" ", 1)[0] == METRICS["kv"]
        ]
        out["kv"] = max(values)
    return out


def ledger_context(ledger: pathlib.Path, attempt: int) -> int:
    """Live context of one attempt: its latest call's prompt + output tokens.

    A call still in flight ("unknown") counts its prompt only; the reserve
    added by the guard covers its output.
    """
    if not ledger.exists():
        return 0
    try:
        rows = json.loads(ledger.read_text())["requests"]
    except (OSError, ValueError, KeyError):
        return 0
    prefix = f"attempt_{attempt}/call-"
    latest, value = -1, 0
    for key, row in rows.items():
        if not key.startswith(prefix) or row.get("status") == "rejected":
            continue
        try:
            index = int(key[len(prefix):])
        except ValueError:
            continue
        if index > latest:
            latest = index
            value = int(row.get("input_tokens", 0))
            if row.get("status") == "reported":
                value += int(row.get("output_tokens", 0))
    return value


class MemoryGuard:
    """Decisions only; the scheduler supplies active tasks and metrics."""

    def __init__(self, settings, root: pathlib.Path, now=time.monotonic):
        self.settings = settings
        self.pool = int(settings.memory_pool_tokens)
        self.root = root
        self.now = now
        self.cap = settings.limits.context_tokens
        self.reserve = settings.memory_reserve_tokens
        self.paused: list[str] = []          # in pause order
        self.claims = 0                      # starts passed, not yet active
        self.window = deque()                # (time, queries, hits)
        self.kv = None
        self.window_hit = None
        self.window_queries = 0.0
        self.last_panic = -math.inf
        self.counters = {"start_waits": 0, "pauses": 0, "resumes": 0,
                         "panic_pauses": 0}

    # ---- live context -------------------------------------------------
    def projected(self, task_id: str, row: dict) -> int:
        ledger = pathlib.Path(row["ledger"])
        current = ledger_context(ledger, row["attempt"])
        return min(self.cap, current + self.reserve)

    def demand(self, active: dict) -> int:
        """Projected live context of running (not paused) tasks."""
        return sum(self.projected(t, r) for t, r in active.items()
                   if t not in self.paused)

    # ---- server signal -------------------------------------------------
    def observe(self, metrics: dict) -> None:
        t = self.now()
        if "kv" in metrics:
            self.kv = metrics["kv"]
        if "queries" in metrics and "hits" in metrics:
            self.window.append((t, metrics["queries"], metrics["hits"]))
            while self.window and t - self.window[0][0] > \
                    self.settings.memory_window_seconds:
                self.window.popleft()
            if len(self.window) >= 2:
                (_, q0, h0), (_, q1, h1) = self.window[0], self.window[-1]
                self.window_queries = q1 - q0
                self.window_hit = ((h1 - h0) / (q1 - q0)
                                   if q1 > q0 else None)

    def _trusted_hit(self) -> float | None:
        """Windowed hit, only when it can mean thrash: enough traffic in the
        window and KV memory nearly full (startup prompts are all new)."""
        if self.window_hit is None or \
                self.window_queries < self.settings.memory_min_window_tokens:
            return None
        if self.kv is None or self.kv < self.settings.memory_hit_kv_floor:
            return None
        return self.window_hit

    def pressure(self) -> str | None:
        hit = self._trusted_hit()
        if hit is not None and hit < self.settings.memory_hit_floor:
            return f"window_hit {hit:.2f}"
        if self.kv is not None and self.kv > self.settings.memory_kv_ceiling:
            return f"kv {self.kv:.2f}"
        return None

    # ---- gates ---------------------------------------------------------
    def can_start(self, active: dict) -> tuple[bool, str]:
        if not active and not self.claims:
            return True, "idle"
        if self.paused:
            return False, "paused_tasks_first"
        reason = self.pressure()
        if reason:
            return False, reason
        total = self.demand(active) + (self.claims + 1) * self.reserve
        if total > self.settings.memory_start_frac * self.pool:
            return False, f"demand {total}"
        return True, "fits"

    def review(self, active: dict) -> list[dict]:
        """Pause or resume tasks; returns the events it caused."""
        events = []
        for task_id in list(self.paused):          # forget finished tasks
            if task_id not in active:
                self.paused.remove(task_id)
                self._unpause_file(task_id)
        running = [t for t in active if t not in self.paused]
        demand = self.demand(active)
        hit = self._trusted_hit()
        panic = hit is not None and hit < self.settings.memory_hit_panic
        overflow = demand > self.settings.memory_pause_frac * self.pool
        t = self.now()
        if len(running) > 1 and (overflow or (
                panic and t - self.last_panic >=
                self.settings.memory_panic_seconds)):
            newest = max(running, key=lambda k: active[k].get("started", 0))
            self.paused.append(newest)
            self._pause_file(newest)
            self.counters["pauses"] += 1
            if panic and not overflow:
                self.last_panic = t
                self.counters["panic_pauses"] += 1
            events.append({"event": "memory_pause", "task_id": newest,
                           "reason": "overflow" if overflow else
                           f"window_hit {hit:.2f}", "demand": demand})
        elif self.paused and not panic and self.pressure() is None:
            oldest = self.paused[0]
            need = self.projected(oldest, active[oldest])
            if not running or demand + need <= \
                    self.settings.memory_resume_frac * self.pool:
                self.paused.pop(0)
                self._unpause_file(oldest)
                self.counters["resumes"] += 1
                events.append({"event": "memory_resume", "task_id": oldest,
                               "demand": demand + need})
        self.snapshot(active, demand)
        return events

    def snapshot(self, active: dict, demand: int | None = None) -> dict:
        demand = self.demand(active) if demand is None else demand
        state = {
            "unix": time.time(), "pool": self.pool, "demand": demand,
            "running": len(active) - len(self.paused),
            "paused": list(self.paused), "window_hit": self.window_hit,
            "window_queries": self.window_queries, "kv": self.kv,
            "pressure": self.pressure(), **self.counters,
        }
        files.atomic_json(self.root / "memory.json", state)
        return state

    def try_claim(self, active: dict) -> tuple[bool, str]:
        """Atomic check-and-reserve for one task start (single event loop)."""
        ok, reason = self.can_start(active)
        if ok:
            self.claims += 1
        return ok, reason

    def settle_claim(self) -> None:
        self.claims = max(0, self.claims - 1)

    def forget(self, task_id: str) -> None:
        """A finished task can no longer be paused; drop its pause file."""
        if task_id in self.paused:
            self.paused.remove(task_id)
        self._unpause_file(task_id)

    # ---- pause files ---------------------------------------------------
    def _pause_file(self, task_id: str) -> None:
        path = self.root / "tasks" / task_id / PAUSE_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"since_unix": time.time()}))

    def _unpause_file(self, task_id: str) -> None:
        (self.root / "tasks" / task_id / PAUSE_FILE).unlink(missing_ok=True)

    def release_all(self) -> None:
        for task_id in self.paused:
            self._unpause_file(task_id)
        self.paused.clear()


def wait_if_paused(attempt_dir: pathlib.Path, deadline: float,
                   poll: float = 2.0, sleep=time.sleep,
                   now=time.monotonic) -> float:
    """Block before a model call while the task's pause file exists.

    Returns the seconds waited. Never waits past the attempt deadline.
    """
    path = attempt_dir.parent / PAUSE_FILE
    started = now()
    while path.exists() and now() < deadline:
        sleep(poll)
    return now() - started
