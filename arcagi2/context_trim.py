"""Bounded context: drop the oldest turns in one big block.

The prefix cache re-reads everything after an edit point, so trimming a
little every call (a rolling window) re-reads the whole tail on every call.
This trims rarely and in large blocks: when a request passes `trim_at`
tokens, the oldest turns are dropped so the kept tail is at most `keep`
tokens, and that cut stays fixed (the prompt prefix is stable, so the cache
hits again) until the request passes `trim_at` once more.

The system prompt and the task message are always kept. The tail always
starts at an assistant message, so tool calls keep their results and the
model's own reasoning in the kept turns stays verbatim. The full
conversation is still saved; only the request is shortened.
"""

from __future__ import annotations

HEAD = 2  # system prompt + task message

NOTE = (
    "\n\n[Context note: {dropped} earlier messages of this attempt were "
    "removed to fit the context window. Your files in the workspace are "
    "unchanged; re-read them if you need earlier work. Continue from the "
    "most recent messages below; do not restart the task.]"
)


def choose_cut(roles: list[str], sizes: list[float], keep: float,
               head: int = HEAD) -> int | None:
    """First index >= head starting the longest assistant-led tail <= keep.

    If no assistant-led tail fits, the last assistant message (shortest
    possible tail). None if there is no assistant message after the head.
    """
    starts = [i for i in range(head, len(roles)) if roles[i] == "assistant"]
    if not starts:
        return None
    tail = 0.0
    totals = {}
    for i in range(len(roles) - 1, head - 1, -1):
        tail += sizes[i]
        totals[i] = tail
    for i in starts:
        if totals[i] <= keep:
            return i
    return starts[-1]


def apply(messages: list[dict], cut: int | None, head: int = HEAD) -> list[dict]:
    """The request view: head (task message + note) and messages[cut:]."""
    if not cut or cut <= head or cut > len(messages):
        return messages
    task = dict(messages[head - 1])
    note = NOTE.format(dropped=cut - head)
    if isinstance(task.get("content"), str):
        task["content"] = task["content"] + note
    else:
        task["content"] = list(task.get("content") or []) + [
            {"type": "text", "text": note}]
    return messages[:head - 1] + [task] + messages[cut:]
