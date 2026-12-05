"""Mini's model adapter for streamed OpenAI-compatible endpoints.

Connection settings are independent of scheduling. Each query makes one SDK
call, preserves reasoning and native tool calls, and journals partial streams.
"""

from __future__ import annotations

import asyncio
import copy
import json
import os
import pathlib
import time

import httpx
import openai

from arcagi2.memory_guard import wait_if_paused
from arcagi2 import budget, config, context_trim, files, transport
from arcagi2.credentials import resolve_api_key

CONTINUE = (
    "Your previous response reached its per-call token limit. Continue from "
    "the preserved reasoning and text above; do not restart the task. If a "
    "tool call was interrupted, emit a new complete tool call. No partial "
    "tool call was executed. The existing task and attempt budgets still apply."
)


def preserve_unexecuted_calls(message: dict) -> None:
    """Keep incomplete or rejected arguments as text, never callable history."""
    calls = message.pop("tool_calls", None)
    if calls:
        message["content"] = (
            (message.get("content") or "")
            + "\n\nUnexecuted tool-call data (not run):\n"
            + json.dumps(calls, ensure_ascii=False)
        )


class Model:
    """Connect Mini to one endpoint with explicit admission and retries."""

    def __init__(
        self,
        endpoint: str,
        settings: config.Config,
        directory: pathlib.Path,
        *,
        seed: int | None,
        deadline: float,
        ledger: budget.TokenBudget,
        number: int = 1,
    ):
        self.endpoint = endpoint
        self.settings = settings
        self.directory = directory
        self.seed = seed
        self.deadline = deadline
        self.ledger = ledger
        self.number = number
        self.calls = 0
        self.generated = 0
        self.memory_paused_seconds = 0.0
        # Bounded context: index of the first kept history message (sticky).
        self.trim_from = None
        self.trims = 0
        # Set by run_attempt: does this attempt hold a demo-passing program?
        self.solved = None
        self.unknown_usage = 0
        self.exact_prompt_count = settings.count_prompt_on_server
        self.prompt_count_source = (
            "server" if self.exact_prompt_count else "estimate"
        )

    def query(self, messages: list[dict], **_kwargs) -> dict:
        """Send one admitted request and return Mini's native action message."""
        from minisweagent.exceptions import FormatError, LimitsExceeded
        from minisweagent.models.utils.actions_toolcall import (
            BASH_TOOL,
            parse_toolcall_actions,
        )

        # Memory guard: a paused task waits here, between calls, until the
        # scheduler resumes it (never past this attempt's deadline).
        self.memory_paused_seconds += wait_if_paused(
            self.directory, self.deadline
        )
        limits = self.settings.limits
        clean = [
            {k: v for k, v in row.items() if k != "extra"} for row in messages
        ]
        full = clean
        clean = context_trim.apply(full, self.trim_from)
        estimate = self.count_prompt(clean, [BASH_TOOL])
        trim_at = self.settings.context_trim_at
        if trim_at and estimate > trim_at:
            clean, estimate = self._trim(full, clean, estimate, BASH_TOOL)
        _, output_left = self.ledger.remaining()
        cap = (
            (
                limits.output_tokens_second_attempt
                or limits.output_tokens_per_attempt
            )
            if self.number == 2
            else (limits.output_tokens_per_attempt)
        )
        _, attempt_left = self.ledger.remaining(self.directory.name)
        attempt_used = self.ledger.output_cap - attempt_left
        allowance = min(
            limits.response_tokens,
            cap - attempt_used,
            limits.context_tokens - limits.context_margin_tokens - estimate,
            output_left,
        )
        reason = None
        if time.monotonic() >= self.deadline:
            reason = "GlobalCutoff"
        elif estimate > limits.max_input_tokens or (
            limits.context_tokens - limits.context_margin_tokens - estimate < 1
        ):
            reason = "ContextAdmission"
        elif self.calls >= limits.model_calls:
            reason = "ModelCallGuard"
        elif (
            self.number == 1
            and self.settings.continue_after
            and attempt_used >= self.settings.continue_after
            and self.solved is not None
            and self.solved()
        ):
            reason = "DemoPerfectAtCheckpoint"
        elif allowance < 1:
            reason = "GeneratedTokenExhaustion"
        if reason:
            raise LimitsExceeded(
                {
                    "role": "exit",
                    "content": reason,
                    "extra": {"exit_status": reason},
                }
            )
        key_name = self.settings.model.api_key_env
        api_key = resolve_api_key(
            key_name,
            require_authenticated=os.environ.get("ARC2_K5_TASK_LIFECYCLE") == "1",
        )
        options = copy.deepcopy(self.settings.model.options)
        body = options.get("extra_body", {})
        if self.exact_prompt_count and any(
            key in body
            for key in ("thinking_budget_tokens", "thinking_token_budget")
        ):
            raise ValueError("token-first profile must not cap reasoning")
        request = {
            **options,
            "model": self.settings.model.name,
            "messages": clean,
            "tools": [BASH_TOOL],
            "max_tokens": allowance,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if self.seed is not None:
            request["seed"] = self.seed
        journal = self.directory / "transport"
        previous = None
        for retry in range(3):
            if self.calls >= limits.model_calls:
                raise transport.StreamFailure("model_call_guard")
            request_id = f"{self.directory.name}/call-{self.calls + 1}"
            try:
                self.ledger.reserve(
                    request_id,
                    estimate
                    if self.exact_prompt_count
                    else min(
                        limits.max_input_tokens,
                        limits.context_tokens - allowance,
                    ),
                    allowance,
                    attempt_cap=cap,
                )
            except ValueError as exc:
                raise LimitsExceeded(
                    {
                        "role": "exit",
                        "content": str(exc),
                        "extra": {"exit_status": "TaskTokenAdmission"},
                    }
                ) from exc
            self.calls += 1
            files.append_jsonl(
                journal / "requests.jsonl",
                {
                    "request_id": request_id,
                    "request": request,
                    "estimated_input_tokens": estimate,
                    "count_source": self.prompt_count_source,
                    "retry_of": previous,
                    "dispatched_unix": time.time(),
                },
            )
            try:
                message, usage, finish = self._stream(
                    request, api_key, request_id
                )
                break
            except transport.StreamFailure as exc:
                retryable = (
                    exc.retryable
                    and exc.usage is None
                    and exc.received_chunks == 0
                )
                if exc.usage is not None:
                    self.ledger.settle(
                        request_id,
                        exc.usage["prompt_tokens"],
                        exc.usage["completion_tokens"],
                        completed_response=False,
                    )
                    self.generated += exc.usage["completion_tokens"]
                elif retryable or exc.dispatched is False:
                    self.ledger.reject(request_id, str(exc))
                else:
                    self.generated += allowance
                    self.unknown_usage += 1
                if not retryable or retry == 2:
                    raise
                previous = request_id
                delay = 2 ** (retry + 1)
                if time.monotonic() + delay >= self.deadline:
                    raise transport.StreamFailure("global_cutoff") from exc
                time.sleep(delay)
        if usage is None:
            self.generated += allowance
            self.unknown_usage += 1
        else:
            self.generated += usage["completion_tokens"]
            self.ledger.settle(
                request_id, usage["prompt_tokens"], usage["completion_tokens"]
            )
        # vLLM's input parser expects reasoning; accept either response alias.
        if message.get("reasoning") is None and isinstance(
            message.get("reasoning_content"), str
        ):
            message["reasoning"] = message["reasoning_content"]
        # Return the assistant response so Mini stores it before feedback.
        feedback = None
        actions = []
        if finish == "length":
            preserve_unexecuted_calls(message)
        else:
            try:
                parsed = openai.types.chat.ChatCompletionMessage.model_validate(
                    message
                )
                actions = parse_toolcall_actions(
                    parsed.tool_calls if finish == "tool_calls" else [],
                    format_error_template="{{ error }}",
                )
            except FormatError as exc:
                feedback = exc.messages[0]["content"]
                preserve_unexecuted_calls(message)
        message["extra"] = {
            "actions": actions,
            "finish_reason": finish,
            "format_feedback": feedback,
            "cost": 0.0,
            "usage": usage,
            "timestamp": time.time(),
        }
        return message

    def _trim(self, full, current, estimate, tool):
        """Move the sticky cut so the kept history fits context_trim_keep."""
        ratio = estimate / max(1, budget.estimate_input(current, [tool]))
        sizes = [budget.estimate_input([m], []) * ratio for m in full]
        cut = context_trim.choose_cut(
            [m.get("role") for m in full], sizes,
            self.settings.context_trim_keep,
        )
        if cut is None or cut <= (self.trim_from or context_trim.HEAD):
            return current, estimate
        before = estimate
        self.trim_from = cut
        self.trims += 1
        trimmed = context_trim.apply(full, cut)
        estimate = self.count_prompt(trimmed, [tool])
        files.append_jsonl(
            self.directory / "transport/trims.jsonl",
            {"call": self.calls + 1, "cut": cut, "messages": len(full),
             "tokens_before": before, "tokens_after": estimate,
             "unix": time.time()},
        )
        return trimmed, estimate

    def count_prompt(self, messages, tools):
        """Use the same renderer/tokenizer as the pinned generation server."""
        if not self.settings.count_prompt_on_server:
            return budget.estimate_input(messages, tools)
        body = self.settings.model.options.get("extra_body", {})
        payload = {
            "model": self.settings.model.name,
            "messages": messages,
            "tools": tools,
            "add_generation_prompt": True,
            "add_special_tokens": False,
            "chat_template_kwargs": body.get("chat_template_kwargs", {}),
        }
        with httpx.Client(
            timeout=min(60, max(0.01, self.deadline - time.monotonic())),
            trust_env=False,
        ) as client:
            response = client.post(
                self.endpoint.removesuffix("/v1").rstrip("/") + "/tokenize",
                json=payload,
            )
            response.raise_for_status()
            counted = response.json()
        count = counted.get("count")
        if type(count) is not int or count < 1:
            raise ValueError("tokenizer returned an invalid prompt count")
        files.append_jsonl(
            self.directory / "transport/tokenization.jsonl",
            {
                "count": count,
                "max_model_len": counted.get("max_model_len"),
                "request": payload,
                "received_unix": time.time(),
            },
        )
        return count

    def _stream(self, request: dict, api_key: str, request_id: str):
        """Bound transport by progress and the global deadline, not task age."""
        return asyncio.run(
            transport.stream_request(
                self.endpoint,
                api_key,
                request,
                request_id,
                self.directory / "transport",
                self.settings.limits,
                self.deadline,
            )
        )

    def format_message(self, **kwargs) -> dict:
        """Preserve native message fields, including reasoning history."""
        return kwargs

    def format_observation_messages(
        self,
        message: dict,
        outputs: list[dict],
        template_vars=None,
    ) -> list[dict]:
        """Continue capped turns or use Mini's formatter for executed tools."""
        from minisweagent.models.utils.actions_toolcall import (
            format_toolcall_observation_messages,
        )

        extra = message["extra"]
        if extra.get("finish_reason") == "length":
            return [{"role": "user", "content": CONTINUE}]
        if extra.get("format_feedback"):
            return [{"role": "user", "content": extra["format_feedback"]}]
        return format_toolcall_observation_messages(
            actions=message["extra"]["actions"],
            outputs=outputs,
            observation_template=(
                "<returncode>{{output.returncode}}</returncode>\n"
                "{{output.exception_info}}\n{{output.output}}"
            ),
            template_vars=template_vars,
        )

    def get_template_vars(self) -> dict:
        """Expose no environment variables or credentials to prompts."""
        return {}

    def serialize(self) -> dict:
        """Record public connection identity and actual local counters."""
        return {
            "info": {
                "model": self.settings.model.name,
                "model_calls": self.calls,
                "generated_tokens": self.generated,
                "unknown_usage_calls": self.unknown_usage,
                "hidden_retries": 0,
            }
        }
