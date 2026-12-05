"""Telemetry."""

from __future__ import annotations

import subprocess
import time


def gpu_sample() -> dict:
    """Collect bounded GPU telemetry without modifying the runtime."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.used,memory.total,"
                "utilization.gpu,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            capture_output=True,
            timeout=8,
        )
        return {
            "at_unix": time.time(),
            "returncode": result.returncode,
            "lines": result.stdout.strip().splitlines(),
            "error": result.stderr[-300:],
        }
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"at_unix": time.time(), "error": f"{type(exc).__name__}: {exc}"}
