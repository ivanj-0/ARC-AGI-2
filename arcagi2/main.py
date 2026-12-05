"""Run the smoke test or the full solver against the notebook's vLLM server."""

from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace

from arcagi2 import config, files, scheduler, submission


def run(args: SimpleNamespace, *, runner=None) -> dict:
    """Start with a complete fallback and validate the final two-slot output."""
    settings = config.load(args.config)
    if not settings.endpoints:
        raise ValueError("the notebook must provide a running vLLM endpoint")
    if not 0 < args.seconds <= 43200:
        raise ValueError("run seconds must fit the 12-hour notebook window")
    if not 0 <= args.cleanup_seconds < args.seconds:
        raise ValueError("cleanup reserve must fit inside the run duration")
    deadline = args.started + args.seconds - args.cleanup_seconds
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    tasks = submission.load_challenges(args.challenges)
    predictions, provenance = submission.build(tasks, {})
    files.atomic_json(args.submission, predictions)
    files.atomic_json(root / "provenance.json", provenance)
    files.atomic_json(root / "config.json", settings.to_dict())
    result = error = None
    try:
        if time.monotonic() >= deadline:
            raise TimeoutError("no time remains for setup and solving")
        controller = scheduler.Scheduler(
            tasks,
            settings,
            root / "solve",
            args.submission,
            nsjail=args.nsjail,
            runtime=args.runtime,
            deadline=deadline,
            pace_deadline=args.pace_deadline,
            **({"runner": runner} if runner is not None else {}),
        )
        result = asyncio.run(controller.run())
        submission.validate_submission(
            tasks, json.loads(args.submission.read_text())
        )
        return result
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        # fn_notebook owns the server and the sandbox runtime during both runs.
        files.atomic_json(
            root / "run.json",
            {
                "result": result,
                "error": error,
                "cleanup_errors": [],
                "seconds": time.monotonic() - args.started,
                "owned_model_servers": 0,
            },
        )
