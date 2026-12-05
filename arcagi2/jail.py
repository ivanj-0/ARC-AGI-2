"""Persistent file workspaces with bounded, isolated Bash execution.

NsJail uses chroot, a dedicated UID and seccomp without Linux namespaces.
Memory is capped per process, not across the process group. The controller
kills and reaps only the process group it created for each command.
"""

from __future__ import annotations

import contextlib
import ctypes
import fcntl
import json
import math
import os
import pathlib
import selectors
import shutil
import signal
import stat
import subprocess
import tempfile
import time

from arcagi2.resources import cpu_slot

DENIED = (
    "socket, socketpair, connect, bind, listen, accept, accept4, "
    "ptrace, process_vm_readv, process_vm_writev, mount, umount, "
    "pivot_root, chroot, setns, unshare, setsid, setpgid, kill, tkill, "
    "tgkill, bpf, perf_event_open, userfaultfd, io_uring_setup, "
    "io_uring_enter, io_uring_register"
)
OUTPUT_BYTES = 65536


class SandboxInfrastructureError(RuntimeError):
    """Trusted sandbox setup or execution infrastructure failed."""


def write_workspace_text(workspace: pathlib.Path, name: str, text: str) -> None:
    """Create a new readable controller file without following file links."""
    if not name or pathlib.Path(name).name != name or name in {".", ".."}:
        raise ValueError("workspace files require a single filename")
    try:
        descriptor = os.open(
            workspace / name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
        )
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(text)
            os.fchmod(stream.fileno(), 0o644)
    except OSError as exc:
        raise SandboxInfrastructureError(
            f"cannot create trusted workspace file {name}: {exc}"
        ) from exc


class SandboxCleanupError(SandboxInfrastructureError):
    """An owned command ended without confirmed descendant cleanup."""

    def __init__(self, result: dict):
        super().__init__("sandbox descendants did not exit")
        self.result = result


def group_members(group: int) -> list[int]:
    """Find live group members; exited zombies cannot execute code."""
    found = []
    for entry in pathlib.Path("/proc").iterdir():
        if entry.name.isdigit():
            try:
                fields = (entry / "stat").read_text().rsplit(") ", 1)[1].split()
                if int(fields[2]) == group and fields[0] not in ("Z", "X"):
                    found.append(int(entry.name))
            except (FileNotFoundError, ProcessLookupError):
                continue
    return found


def _stop_group(process: subprocess.Popen) -> None:
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    process.wait(timeout=2)
    until = time.monotonic() + 5
    while True:
        with contextlib.suppress(ChildProcessError):
            while os.waitpid(-process.pid, os.WNOHANG)[0]:
                pass
        members = group_members(process.pid)
        if not members:
            return
        if time.monotonic() >= until:
            raise RuntimeError(f"sandbox descendants did not exit: {members}")
        time.sleep(0.02)


def run_command(args: list[str], seconds: float) -> dict:
    """Run one owned process group, bound output and clean up on all exits.

    Args:
        args: Complete trusted NsJail command, with Bash source as one argument.
        seconds: Remaining wall allowance, including subprocess startup.

    Returns:
        Mini's tool observation plus an explicit completion reason.
    """
    if seconds <= 0:
        raise TimeoutError("sandbox deadline reached")
    output = bytearray()
    reason = "completed"
    started = time.monotonic()
    process = subprocess.Popen(
        args,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        env={"PATH": "/usr/bin:/bin"},
    )
    failure = None
    cleanup_failure = None
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(process.stdout, selectors.EVENT_READ)
            while True:
                if time.monotonic() - started >= seconds:
                    reason = "timeout"
                    break
                if not selector.select(0.025):
                    if process.poll() is not None:
                        break
                    continue
                chunk = os.read(process.stdout.fileno(), 8192)
                if not chunk:
                    break
                room = OUTPUT_BYTES - len(output)
                output.extend(chunk[:room])
                if len(chunk) > room:
                    reason = "output_limit"
                    break
        if reason == "completed":
            try:
                process.wait(timeout=min(0.5, seconds))
            except subprocess.TimeoutExpired:
                reason = "timeout"
    except BaseException as exc:
        failure = exc
    finally:
        try:
            _stop_group(process)
        except Exception as exc:
            cleanup_failure = exc
        finally:
            process.stdout.close()
    # Replacement characters must not expand the model-visible byte limit.
    text = output.decode(errors="replace").encode()[:OUTPUT_BYTES]
    result = {
        "output": text.decode(errors="ignore"),
        "returncode": process.returncode if reason == "completed" else -1,
        "exception_info": "" if reason == "completed" else reason,
        "reason": reason,
        "seconds": time.monotonic() - started,
        "group_id": process.pid,
        "leftovers": [],
        "cleanup_verified": cleanup_failure is None,
    }
    if cleanup_failure is not None:
        result.update(
            reason="cleanup_failed",
            command_reason=reason,
            exception_info=(
                f"{type(cleanup_failure).__name__}: {cleanup_failure}"
            ),
        )
        raise SandboxCleanupError(result) from cleanup_failure
    if failure is not None:
        result.update(
            reason="interrupted", exception_info=type(failure).__name__
        )
        failure.result = result
        raise failure
    return result


class NsJailEnvironment:
    """One attempt's private writable files and root-owned runtime.

    Runtime files are linked between attempts to avoid repeated copying. Each
    live environment holds a UID lease; child process limits cannot interfere
    with another attempt using this runtime.
    """

    def __init__(
        self,
        binary: pathlib.Path,
        runtime: pathlib.Path,
        *,
        deadline: float,
        journal: pathlib.Path,
        memory_mib: int = 1024,
        command_seconds: float = 30,
    ):
        if os.geteuid() != 0 or runtime.stat().st_uid != 0:
            raise PermissionError(
                "NsJail needs a root-owned controller/runtime"
            )
        if ctypes.CDLL(None).prctl(36, 1, 0, 0, 0) != 0:
            raise RuntimeError("cannot enable sandbox descendant reaping")
        self.binary = binary.resolve(strict=True)
        self.deadline = deadline
        self.journal = journal
        self.memory_mib = memory_mib
        self.command_seconds = command_seconds
        self._lease = None
        with cpu_slot(self.deadline):
            self._prepare(runtime)

    def _prepare(self, runtime: pathlib.Path) -> None:
        """Set up one workspace while holding a CPU-tool slot."""
        self.root = pathlib.Path(
            tempfile.mkdtemp(
                prefix="arc2-jail-",
                dir=runtime.parent,
            )
        )
        try:
            self.uid = self._lease_uid(runtime.parent / "uid-leases")
            shutil.copytree(
                runtime, self.root, dirs_exist_ok=True, copy_function=os.link
            )
            self.root.chmod(0o755)
            device = self.root / "dev"
            device.mkdir(mode=0o755)
            os.mknod(device / "null", stat.S_IFCHR | 0o666, os.makedev(1, 3))
            (device / "null").chmod(0o666)
            self.workspace = self.root / "workspace"
            for path in (self.workspace, self.root / "tmp"):
                path.mkdir(mode=0o700)
                os.chown(path, self.uid, self.uid)
        except BaseException:
            self.close()
            raise

    def _lease_uid(self, directory: pathlib.Path) -> int:
        directory.mkdir(mode=0o700, exist_ok=True)
        active_uids = set()
        for process in pathlib.Path("/proc").glob("[0-9]*"):
            with contextlib.suppress(OSError):
                active_uids.add(process.stat().st_uid)
        for uid in range(60000, 65000):
            lease = (directory / str(uid)).open("a")
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                lease.close()
                continue
            # Never share a UID with an unrelated process already on this host.
            if uid in active_uids:
                lease.close()
                continue
            self._lease = lease
            return uid
        raise RuntimeError("no sandbox UID available")

    def execute(self, action: dict, cwd: str = "") -> dict:
        """Run one Bash action in this workspace and append its receipt."""
        with cpu_slot(self.deadline):
            return self._execute(action, cwd)

    def _execute(self, action: dict, cwd: str) -> dict:
        """Execute after resource admission without changing the command."""
        if cwd and cwd != "/workspace":
            raise ValueError(
                "the controller fixes the sandbox working directory"
            )
        command = action.get("command")
        if not isinstance(command, str) or not command.strip():
            raise ValueError("Bash requires a nonempty command")
        seconds = min(self.command_seconds, self.deadline - time.monotonic())
        args = [
            str(self.binary),
            "-Mo",
            "--quiet",
            "--chroot",
            str(self.root),
            "--cwd",
            "/workspace",
            "--user",
            str(self.uid),
            "--group",
            str(self.uid),
            "--disable_proc",
            "--skip_setsid",
            "--time_limit",
            str(max(1, math.ceil(seconds))),
            "--rlimit_as",
            str(self.memory_mib),
            "--rlimit_cpu",
            "30",
            "--rlimit_nofile",
            "64",
            "--rlimit_nproc",
            "16",
            "--seccomp_string",
            f"ERRNO(1) {{ {DENIED} }} DEFAULT ALLOW",
        ]
        for value in (
            "PATH=/usr/bin:/bin",
            "HOME=/workspace",
            "OPENBLAS_NUM_THREADS=1",
            "OMP_NUM_THREADS=1",
            "PYTHONDONTWRITEBYTECODE=1",
        ):
            args += ["--env", value]
        args += [
            "--disable_clone_new" + name
            for name in ("net", "user", "ns", "pid", "ipc", "uts", "cgroup")
        ]
        args += ["--", "/usr/bin/bash", "--noprofile", "--norc", "-c", command]
        try:
            result = run_command(args, seconds)
        except BaseException as exc:
            result = getattr(
                exc,
                "result",
                {
                    "reason": "execution_unresolved",
                    "returncode": None,
                    "exception_info": f"{type(exc).__name__}: {exc}",
                },
            )
            self._record(command, result)
            raise
        self._record(command, result)
        return result

    def _record(self, command: str, result: dict) -> None:
        """Save outcomes even when command or verifier cleanup raises."""
        self.journal.parent.mkdir(parents=True, exist_ok=True)
        with self.journal.open("a") as stream:
            stream.write(json.dumps({"command": command, **result}) + "\n")

    def read_solution(self) -> str:
        """Read only a bounded regular solution.py, never a link or device."""
        fd = os.open(
            self.workspace / "solution.py",
            os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
        )
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError(
                    "solution.py must be a single-link regular file"
                )
            source = stream.read(OUTPUT_BYTES + 1)
        if len(source) > OUTPUT_BYTES:
            raise ValueError("solution.py exceeds 64 KiB")
        return source.decode("utf-8")

    def close(self) -> None:
        """Remove the disposable files and release this environment's UID."""
        with cpu_slot(max(self.deadline, time.monotonic() + 10)):
            shutil.rmtree(self.root, ignore_errors=True)
            if self._lease is not None:
                self._lease.close()
                self._lease = None

    def __enter__(self) -> NsJailEnvironment:
        return self

    def __exit__(self, *_args) -> None:
        self.close()
