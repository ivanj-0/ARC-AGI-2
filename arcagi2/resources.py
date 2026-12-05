"""Optional host-wide CPU slots for concurrent sandbox work."""

from __future__ import annotations

import contextlib
import contextvars
import fcntl
import os
import pathlib
import time

_DEPTH = contextvars.ContextVar("arc2_cpu_slot_depth", default=0)


@contextlib.contextmanager
def cpu_slot(deadline: float):
    """Limit jail work when a campaign supplies a slot path.

    Reentry in the same synchronous operation is allowed so failed setup can
    still clean up. Without the optional environment variable this is a no-op.
    ARC2_CPU_SLOTS sets a positive slot count, defaulting to four. All processes
    sharing the slot path must use the same count.
    """
    root = os.environ.get("ARC2_CPU_SLOTS_ROOT")
    if not root or _DEPTH.get():
        yield
        return
    try:
        count = int(os.environ.get("ARC2_CPU_SLOTS", "4"))
    except ValueError as exc:
        raise ValueError("ARC2_CPU_SLOTS must be a positive integer") from exc
    if count < 1:
        raise ValueError("ARC2_CPU_SLOTS must be a positive integer")
    directory = pathlib.Path(root)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    while time.monotonic() < deadline:
        for number in range(count):
            with (directory / str(number)).open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                token = _DEPTH.set(1)
                try:
                    yield
                finally:
                    _DEPTH.reset(token)
                return
        time.sleep(0.025)
    raise TimeoutError("campaign CPU queue deadline reached")
