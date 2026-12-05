"""Supervise bootstrap and all observed Linux descendant processes."""

from __future__ import annotations

import ctypes
import json
import os
import pathlib
import signal
import subprocess
import threading
import time


def _immutable(path: pathlib.Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _observe_proc(
    pid: int,
) -> tuple[tuple[int, int, int] | None, str, str | None]:
    """A missing PID, an exited zombie, and an unreadable PID are distinct."""
    try:
        raw = pathlib.Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return None, "gone", None
    except OSError as exc:
        return None, "unreadable", f"{type(exc).__name__}: {exc}"
    try:
        data = raw.rsplit(") ", 1)[1].split()
        state = data[0]
        if state == "Z":
            return None, "exited_zombie", None
        if not state or len(data) <= 19:
            raise ValueError("incomplete proc stat")
        return (int(data[1]), int(data[2]), int(data[19])), "alive", None
    except (IndexError, ValueError) as exc:
        return None, "malformed", f"{type(exc).__name__}: {exc}"


def _proc(pid: int) -> tuple[int, int, int] | None:
    state, _, _ = _observe_proc(pid)
    return state


def _observed_known(
    known: dict[int, tuple[int, int, int]],
) -> tuple[dict[int, tuple[int, int, int]], dict[int, dict]]:
    """Read each PID once; never signal a reused or unverified identity."""
    alive = {}
    unresolved = {}
    for pid, original in tuple(known.items()):
        observed, status, error = _observe_proc(pid)
        if status == "alive" and observed is not None:
            if observed[2] == original[2]:
                alive[pid] = observed
            # A different start tick is a reused PID, not our descendant.
        elif status in {"unreadable", "malformed"}:
            unresolved[pid] = {
                "expected_start_ticks": original[2],
                "observation_status": status,
                "error": error,
            }
    return alive, unresolved


def _children_of(seeds: set[int]) -> set[int]:
    """Follow owned descendants without repeatedly scanning the whole host."""
    family = set(seeds)
    pending = list(seeds)
    while pending:
        parent = pending.pop()
        try:
            threads = list(pathlib.Path(f"/proc/{parent}/task").iterdir())
        except (FileNotFoundError, ProcessLookupError):
            continue
        for thread in threads:
            try:
                children = (thread / "children").read_text().split()
            except (FileNotFoundError, ProcessLookupError):
                continue
            for raw in children:
                pid = int(raw)
                state, status, error = _observe_proc(pid)
                if status in {"unreadable", "malformed"}:
                    raise RuntimeError(
                        f"cannot observe owned child /proc/{pid}: {error}"
                    )
                if state and state[0] == parent and pid not in family:
                    family.add(pid)
                    pending.append(pid)
    return family


def _subreaper() -> None:
    # Linux PR_SET_CHILD_SUBREAPER: orphaned sessioned sandboxes reparent here.
    if ctypes.CDLL(None).prctl(36, 1, 0, 0, 0) != 0:
        raise OSError("cannot enable Linux child subreaper")


def supervise(
    command: list[str],
    *,
    cwd: str | pathlib.Path,
    env: dict,
    root: str | pathlib.Path,
    timeout: float = 5400,
    grace_seconds: float = 5,
    poll_seconds: float = 0.05,
    maximum_timeout: float = 5400,
    deadline: float | None = None,
) -> dict:
    """Supervise bootstrap and descendants within the wall deadline."""
    started = time.monotonic()
    if not command or not 0 < timeout <= maximum_timeout or grace_seconds <= 0:
        raise ValueError("held lifecycle requires command and bounded deadline")
    deadline = (
        min(started + timeout, deadline)
        if deadline is not None
        else started + timeout
    )
    if deadline <= started:
        raise TimeoutError("notebook deadline reached before supervision")
    _subreaper()
    baseline_children = _children_of({os.getpid()})
    root = pathlib.Path(root)
    root.mkdir(parents=True, exist_ok=False)
    _immutable(
        root / "LIFECYCLE_STARTUP.json",
        {
            "event": "supervisor_started_before_bootstrap",
            "unix_time": time.time(),
            "deadline_seconds": timeout,
            "command": command,
        },
    )
    process = None
    known: dict[int, tuple[int, int, int]] = {}
    stop_tracking = threading.Event()
    tracker_error = []
    tracker = None

    def scan() -> None:
        if process is None:
            return
        try:
            root_identity = known.get(process.pid)
            live_root = _proc(process.pid)
            # Never follow a reused process ID after the bootstrap leader
            # exits; otherwise an unrelated new process could be registered.
            family = (
                _children_of({process.pid})
                if root_identity is not None
                and live_root is not None
                and live_root[2] == root_identity[2]
                else set()
            )
            # A separate-session sandbox orphan is adopted by this subreaper.
            family |= {
                pid
                for pid in _children_of({os.getpid()})
                if pid not in baseline_children and pid != os.getpid()
            }
            for pid in family:
                if pid != os.getpid():
                    state = _proc(pid)
                    if state:
                        known[pid] = state
        except BaseException as exc:
            issue = f"{type(exc).__name__}: {exc}"
            if issue not in tracker_error:
                tracker_error.append(issue)

    def monitor() -> None:
        while not stop_tracking.is_set():
            scan()
            stop_tracking.wait(poll_seconds)

    status = "error"
    exit_code = None
    error = None
    try:
        if time.monotonic() >= deadline:
            raise TimeoutError("notebook deadline reached before bootstrap")
        process = subprocess.Popen(
            command, cwd=cwd, env=env, start_new_session=True
        )
        state = _proc(process.pid)
        if state is None:
            raise RuntimeError("bootstrap process disappeared before tracking")
        known[process.pid] = state
        tracker = threading.Thread(target=monitor, daemon=True)
        tracker.start()
        try:
            # Reserve bounded cleanup time *inside* the allocated ceiling.
            cleanup_reserve = min(timeout * 0.5, 2 * grace_seconds + 5)
            exit_code = process.wait(
                timeout=max(0, deadline - time.monotonic() - cleanup_reserve)
            )
            status = "normal_exit" if exit_code == 0 else "error_exit"
        except subprocess.TimeoutExpired:
            status = "timeout"
            error = (
                "whole-lifecycle work deadline expired; cleanup "
                "reserve activated"
            )
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        cleanup_errors: list[str] = []
        if process is not None:
            scan()
        stop_tracking.set()
        if tracker is not None:
            tracker.join(timeout=min(1, max(0, deadline - time.monotonic())))
        try:
            _immutable(
                root / "LIFECYCLE_STOP.json",
                {
                    "event": "bootstrap_terminated_or_deadline_reached",
                    "status": status,
                    "exit_code": exit_code,
                    "error": error,
                    "elapsed_seconds": time.monotonic() - started,
                    "observed_processes": {
                        str(pid): state for pid, state in known.items()
                    },
                    "tracker_errors": tracker_error,
                },
            )
        except BaseException as exc:
            cleanup_errors.append(f"stop receipt: {type(exc).__name__}: {exc}")
        # Recheck PID start ticks before every signal; never target an unrelated
        # reused PID. Terminate registered separate sessions as well as root.
        unresolved_observations = {}

        def alive() -> dict[int, tuple[int, int, int]]:
            nonlocal unresolved_observations
            scan()
            current, unresolved_observations = _observed_known(known)
            return current

        signaled = []
        try:
            for sig in (signal.SIGTERM, signal.SIGKILL):
                current = alive()
                groups = {state[1] for state in current.values()}
                for group in groups:
                    if group <= 1 or group == os.getpgrp():
                        continue
                    # Re-observe a group member immediately before signaling.
                    # An old group ID alone is not sufficient identity proof.
                    members = [
                        pid
                        for pid, state in current.items()
                        if state[1] == group
                    ]
                    if not any(
                        _observed_known({pid: known[pid]})[0].get(
                            pid, (0, 0, 0)
                        )[1]
                        == group
                        for pid in members
                    ):
                        continue
                    try:
                        os.killpg(group, sig)
                        signaled.append(
                            {"group": group, "signal": signal.Signals(sig).name}
                        )
                    except ProcessLookupError:
                        pass
                    except OSError as exc:
                        cleanup_errors.append(f"signal group {group}: {exc}")
                for pid in current:
                    if pid not in _observed_known({pid: known[pid]})[0]:
                        continue
                    try:
                        os.kill(pid, sig)
                        signaled.append(
                            {"pid": pid, "signal": signal.Signals(sig).name}
                        )
                    except ProcessLookupError:
                        pass
                    except OSError as exc:
                        cleanup_errors.append(f"signal pid {pid}: {exc}")
                signal_deadline = min(
                    deadline, time.monotonic() + grace_seconds
                )
                while alive() and time.monotonic() < signal_deadline:
                    time.sleep(min(0.05, grace_seconds))
        except BaseException as exc:
            cleanup_errors.append(
                f"cleanup signaling: {type(exc).__name__}: {exc}"
            )
            # Even a failed discovery pass cannot skip the known bootstrap
            # process group's final kill attempt.
            if process is not None:
                try:
                    observed, status, _ = _observe_proc(process.pid)
                    original = known.get(process.pid)
                    if (
                        status == "alive"
                        and observed is not None
                        and original is not None
                        and observed[2] == original[2]
                    ):
                        os.killpg(process.pid, signal.SIGKILL)
                    elif status in {"unreadable", "malformed"}:
                        cleanup_errors.append(
                            "root PID identity unreadable; unsafe to signal"
                        )
                except ProcessLookupError:
                    pass
                except OSError as kill_exc:
                    cleanup_errors.append(f"root group kill: {kill_exc}")
        if process is not None:
            try:
                process.wait(
                    timeout=min(1, max(0, deadline - time.monotonic()))
                )
            except subprocess.TimeoutExpired:
                pass
            except BaseException as exc:
                cleanup_errors.append(
                    f"bootstrap reap: {type(exc).__name__}: {exc}"
                )
        try:
            remaining = {str(pid): state for pid, state in alive().items()}
            unresolved = {
                str(pid): row for pid, row in unresolved_observations.items()
            }
        except BaseException as exc:
            remaining = {str(pid): state for pid, state in known.items()}
            unresolved = {
                str(pid): {"observation_status": "failed"} for pid in known
            }
            cleanup_errors.append(
                f"final discovery: {type(exc).__name__}: {exc}"
            )
        cleanup_verified = (
            not remaining
            and not unresolved
            and not cleanup_errors
            and not tracker_error
        )
        try:
            _immutable(
                root / "LIFECYCLE_CLEANUP.json",
                {
                    "event": "verified_process_cleanup",
                    "remaining_processes": remaining,
                    "unresolved_processes": unresolved,
                    "all_observed_descendants_gone": cleanup_verified,
                    "signals": signaled,
                    "elapsed_seconds": time.monotonic() - started,
                    "cleanup_errors": cleanup_errors,
                    "tracker_errors": tracker_error,
                },
            )
        except BaseException as exc:
            cleanup_errors.append(
                f"cleanup receipt: {type(exc).__name__}: {exc}"
            )
    if not cleanup_verified or cleanup_errors:
        raise RuntimeError(
            "held lifecycle cleanup could not be attested: "
            + "; ".join(
                cleanup_errors
                + tracker_error
                + list(remaining)
                + list(unresolved)
            )
        )
    if error:
        raise RuntimeError(error)
    if exit_code:
        raise subprocess.CalledProcessError(exit_code, command)
    return {
        "status": status,
        "elapsed_seconds": time.monotonic() - started,
        "cleanup_verified": True,
    }
