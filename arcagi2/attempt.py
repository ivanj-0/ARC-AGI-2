"""Isolate each synchronous Mini attempt behind a supervised process."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import pathlib
import signal
import sys
import time

from arcagi2 import config, files, lifecycle


async def run_attempt(
    task: dict,
    number: int,
    endpoint: str,
    directory: pathlib.Path,
    settings: config.Config,
    *,
    nsjail: pathlib.Path,
    runtime: pathlib.Path,
    ledger: pathlib.Path,
    deadline: float,
    worker_module: str = "arcagi2.coding",
) -> dict:
    """Run one owned controller, preserving evidence before propagating cancel.

    The supervisor is a separate process, so its descendant tracking cannot
    accidentally claim another concurrent attempt's processes.
    """
    job_file = directory.parent / f"{directory.name}.json"
    files.atomic_json(
        job_file,
        {
            "task": task,
            "number": number,
            "endpoint": endpoint,
            "directory": str(directory.resolve()),
            "config": settings.to_dict(),
            "nsjail": str(nsjail.resolve()),
            "runtime": str(runtime.resolve()),
            "ledger": str(ledger.resolve()),
            "deadline": deadline,
            "worker_module": worker_module,
        },
    )
    control = directory.parent / f"{directory.name}-controller"
    control.mkdir()
    cancelled = False
    timed_out = False
    with (control / "worker.log").open("w") as log:
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "arcagi2.attempt",
            "--job",
            str(job_file),
            "--control",
            str(control),
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
        waiter = asyncio.create_task(process.wait())
        try:
            await asyncio.wait_for(
                asyncio.shield(waiter), max(0.01, deadline - time.monotonic())
            )
        except (TimeoutError, asyncio.CancelledError) as exc:
            cancelled = isinstance(exc, asyncio.CancelledError)
            timed_out = not cancelled
            if process.returncode is None:
                process.terminate()
            # SIGTERM asks the supervisor to clean up; it does not abandon Mini.
            try:
                await asyncio.wait_for(asyncio.shield(waiter), 10)
            except TimeoutError as error:
                raise RuntimeError(
                    "attempt supervisor did not release resources"
                ) from error
        finally:
            cleanup = control / "lifecycle/LIFECYCLE_CLEANUP.json"
            startup = control / "lifecycle/LIFECYCLE_STARTUP.json"
            released = (
                json.loads(cleanup.read_text())["all_observed_descendants_gone"]
                if cleanup.exists()
                else not startup.exists()
            )
            receipt = {
                "attempt": number,
                "exit_code": process.returncode,
                "cancelled": cancelled,
                "timed_out": timed_out,
                "cleanup_verified": released,
            }
            if cleanup.exists():
                receipt["inner_supervisor"] = json.loads(cleanup.read_text())
            terminal = control / "lifecycle/LIFECYCLE_STOP.json"
            if terminal.exists():
                receipt["inner_terminal"] = json.loads(terminal.read_text())
            files.atomic_json(control / "receipt.json", receipt)
    if not released:
        raise RuntimeError("attempt cleanup was not verified")
    if cancelled:
        raise asyncio.CancelledError
    agent_receipt = directory / "receipt.json"
    result = (
        json.loads(agent_receipt.read_text())
        if agent_receipt.exists()
        else {
            "exit_status": "NotStarted",
            "error": "attempt produced no receipt",
        }
    )
    return {**result, "controller": receipt}


def main() -> None:
    """Own Mini and clean up its sandbox descendants."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=pathlib.Path, required=True)
    parser.add_argument("--control", type=pathlib.Path, required=True)
    args = parser.parse_args()
    job = json.loads(args.job.read_text())
    remaining = job["deadline"] - time.monotonic()
    if remaining <= 0:
        return

    def cancel(*_args):
        raise InterruptedError("attempt controller cancelled")

    signal.signal(signal.SIGTERM, cancel)
    lifecycle.supervise(
        [
            sys.executable,
            "-m",
            job.get("worker_module", "arcagi2.coding"),
            "--job",
            str(args.job),
        ],
        cwd=pathlib.Path.cwd(),
        env=dict(os.environ),
        root=args.control / "lifecycle",
        timeout=remaining,
        maximum_timeout=max(remaining, 1),
        deadline=job["deadline"],
        grace_seconds=1,
    )


if __name__ == "__main__":
    main()
