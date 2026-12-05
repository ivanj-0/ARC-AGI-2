"""Shared task token reservations and explicit accounting for unknown usage."""

from __future__ import annotations

import contextlib
import fcntl
import json
import pathlib

from arcagi2 import files


def estimate_input(messages: list[dict], tools: list[dict]) -> int:
    """Use the existing conservative text estimate, not reported token usage."""
    payload = json.dumps(
        {"messages": messages, "tools": tools}, ensure_ascii=True
    )
    return int(len(payload) * 0.85) + 32 * len(messages)


class TokenBudget:
    """Reserve input/output before dispatch; settle only authoritative usage.

    A failed or interrupted call retains its full reservation. Attempts share
    this ledger, so increasing their count does not silently increase task caps.
    """

    def __init__(self, path: pathlib.Path, input_cap: int, output_cap: int):
        self.path = path
        self.input_cap = input_cap
        self.output_cap = output_cap

    def read(self) -> dict:
        """Return the current ledger, including unresolved reservations."""
        if not self.path.exists():
            return {
                "input_cap": self.input_cap,
                "output_cap": self.output_cap,
                "requests": {},
            }
        data = json.loads(self.path.read_text())
        if (
            data["input_cap"] != self.input_cap
            or data["output_cap"] != self.output_cap
        ):
            raise ValueError("task token limits changed during the run")
        return data

    @contextlib.contextmanager
    def _locked(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def remaining(self, attempt: str | None = None) -> tuple[int, int]:
        """Return unreserved input and output allowances."""
        rows = [
            row
            for key, row in self.read()["requests"].items()
            if attempt is None or key.startswith(attempt + "/")
        ]
        return (
            self.input_cap - sum(row["input_tokens"] for row in rows),
            self.output_cap - sum(row["output_tokens"] for row in rows),
        )

    def reserve(
        self,
        request_id: str,
        inputs: int,
        outputs: int,
        attempt_cap: int | None = None,
    ) -> None:
        """Admit one unique request or fail before sending it."""
        if (
            type(inputs) is not int
            or type(outputs) is not int
            or inputs < 1
            or outputs < 1
        ):
            raise ValueError("token reservations must be positive integers")
        with self._locked():
            data = self.read()
            if request_id in data["requests"]:
                raise ValueError("duplicate request ID")
            input_left, output_left = self.remaining()
            if attempt_cap is not None:
                prefix = request_id.split("/", 1)[0] + "/"
                used = sum(
                    row["output_tokens"]
                    for key, row in data["requests"].items()
                    if key.startswith(prefix)
                )
                if used + outputs > attempt_cap:
                    raise ValueError("attempt token allowance exhausted")
            if inputs > input_left or outputs > output_left:
                raise ValueError("task token allowance exhausted")
            data["requests"][request_id] = {
                "status": "unknown",
                "input_tokens": inputs,
                "output_tokens": outputs,
            }
            files.atomic_json(self.path, data)

    def reject(self, request_id: str, reason: str) -> None:
        """Release only a dispatch known not to have been accepted."""
        with self._locked():
            data = self.read()
            row = data["requests"][request_id]
            if row["status"] != "unknown":
                raise ValueError("only an unaccepted request may be rejected")
            row.update(
                status="rejected",
                input_tokens=0,
                output_tokens=0,
                reason=reason,
            )
            files.atomic_json(self.path, data)

    def settle(
        self,
        request_id: str,
        inputs: int,
        outputs: int,
        completed_response: bool = True,
    ) -> None:
        """Settle a reservation using bounded provider-reported usage."""
        with self._locked():
            data = self.read()
            row = data["requests"][request_id]
            if (
                row["status"] != "unknown"
                or type(inputs) is not int
                or type(outputs) is not int
                or not 0 <= inputs <= row["input_tokens"]
                or not 0 <= outputs <= row["output_tokens"]
            ):
                raise ValueError("invalid reported token usage")
            row.update(
                status="reported",
                input_tokens=inputs,
                output_tokens=outputs,
                completed_response=completed_response,
            )
            files.atomic_json(self.path, data)
