"""Small durable writers for results, traces and terminal receipts."""

from __future__ import annotations

import json
import os
import pathlib
import time


def atomic_json(path: pathlib.Path, payload) -> None:
    """Atomically replace a complete JSON artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def immutable_json(path: pathlib.Path, payload) -> None:
    """Write a receipt once and reject an accidental overwrite."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def append_jsonl(path: pathlib.Path, payload: dict) -> None:
    """Flush one event so interruption preserves earlier observations."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, separators=(",", ":")) + "\n")
        stream.flush()


def commit_generation(
    root: pathlib.Path, payload: dict, output: pathlib.Path
) -> None:
    """Commit one authoritative generation before publishing its live views."""
    name = f"{time.time_ns()}.json"
    immutable_json(root / "output_generations" / name, payload)
    atomic_json(root / "OUTPUT_CURRENT.json", {"generation": name})
    atomic_json(output, payload["submission"])
    for path in {root / "provenance.json", output.with_name("provenance.json")}:
        atomic_json(path, payload["provenance"])


def recover_generation(root: pathlib.Path, output: pathlib.Path) -> dict:
    """Rebuild views from committed evidence without executing any request."""
    name = json.loads((root / "OUTPUT_CURRENT.json").read_text())["generation"]
    if pathlib.Path(name).name != name:
        raise ValueError("invalid output generation name")
    payload = json.loads((root / "output_generations" / name).read_text())
    atomic_json(output, payload["submission"])
    for path in {root / "provenance.json", output.with_name("provenance.json")}:
        atomic_json(path, payload["provenance"])
    return payload
