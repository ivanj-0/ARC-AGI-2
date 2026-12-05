"""One explicit shared credential for authenticated K5 server and task clients."""
from __future__ import annotations
import os


def resolve_api_key(key_name: str | None, *, require_authenticated: bool = False) -> str:
    name = key_name or "VLLM_API_KEY"
    value = os.environ.get(name)
    if require_authenticated:
        if not value or not value.strip() or value == "local-runtime":
            raise ValueError(
                f"Authenticated K5 task lifecycle requires a non-placeholder {name}; "
                "configure the same secret on the server and all task/model clients"
            )
        return value
    if key_name and not value:
        raise ValueError(f"credential environment variable missing: {key_name}")
    # Preserve unauthenticated feature-off compatibility; task APIs never use it.
    return value or "local-runtime"
