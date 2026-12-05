"""Readable settings shared by API experiments and the Kaggle deployment."""

from __future__ import annotations

import dataclasses
import json
import math
import pathlib
import urllib.parse


@dataclasses.dataclass(frozen=True)
class Model:
    """An OpenAI-compatible connection; credentials stay in the environment."""

    name: str = "qwen3.8-27b"
    api_key_env: str | None = None
    options: dict = dataclasses.field(
        default_factory=lambda: {
            "temperature": 1.0,
            "top_p": 0.95,
            "extra_body": {
                "thinking_budget_tokens": 4096,
                "chat_template_kwargs": {
                    "enable_thinking": True,
                    "preserve_thinking": True,
                },
            },
        }
    )

    def __post_init__(self):
        reserved = {
            "model",
            "messages",
            "tools",
            "stream",
            "stream_options",
            "max_tokens",
            "timeout",
            "api_key",
            "base_url",
            "seed",
        }
        extra = self.options.get("extra_body", {})
        if (
            not self.name
            or not isinstance(extra, dict)
            or reserved.intersection(self.options)
            or reserved.intersection(extra)
        ):
            raise ValueError("invalid model name or reserved request option")


@dataclasses.dataclass(frozen=True)
class Limits:
    """Explicit token, action, wall and per-process memory allowances."""

    context_tokens: int = 65536
    max_input_tokens: int = 56000
    response_tokens: int = 8192
    output_tokens_per_attempt: int = 16384
    output_tokens_second_attempt: int | None = None
    input_tokens_per_task: int = 256000
    output_tokens_per_task: int = 32768
    model_calls: int = 6
    tool_calls: int = 8
    attempt_seconds: float | None = 150
    task_seconds: float | None = 300
    context_margin_tokens: int = 0
    first_progress_seconds: float = 600
    idle_progress_seconds: float = 300
    request_seconds: float = 3600
    command_seconds: float = 30
    memory_mib: int = 1024

    def __post_init__(self):
        for field in dataclasses.fields(self):
            value = getattr(self, field.name)
            if value is None and field.name in {
                "attempt_seconds",
                "task_seconds",
                "output_tokens_second_attempt",
            }:
                continue
            if (
                field.name == "context_margin_tokens"
                and type(value) is int
                and value == 0
            ):
                continue
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{field.name} must be positive")
            if not field.name.endswith("seconds") and type(value) is not int:
                raise ValueError(f"{field.name} must be an integer")
        if self.max_input_tokens >= self.context_tokens:
            raise ValueError("input allowance must leave room for a response")


@dataclasses.dataclass(frozen=True)
class Config:
    """Scheduling is independent of model connections and output selection."""

    workers: int = 4
    attempts_per_task: int = 2
    duplicate_single_prediction: bool = False
    count_prompt_on_server: bool = False
    admission_levels: tuple[int, ...] = ()
    # Pacer: each new attempt gets the largest output cap in pacer_steps that
    # the measured server rate can still deliver for all unstarted tasks
    # (assumed to use pacer_use of their cap) before the pace deadline.
    pacer_steps: tuple[int, ...] = ()
    pacer_use: float = 0.765
    pacer_margin_seconds: float = 1200
    # Tail retries: once every first attempt has been admitted, idle workers
    # give one more paced attempt to tasks with no demo-passing answer. They
    # never shrink first attempts' caps and stop with tail_retry_min_seconds
    # of pace time left, so the run still ends on schedule.
    tail_retries: bool = False
    tail_retry_min_seconds: float = 1800
    # Long policy (0 disables each). A first attempt that passes its
    # demonstrations stops at its first call past continue_after output
    # tokens; one without a passing program continues to its full cap.
    continue_after: int = 0
    # Tail retries also cover tasks first solved after retry_solved_after
    # tokens. Order: unsolved, solved after continue_after, solved after
    # retry_solved_after; task order within each group.
    retry_solved_after: int = 0
    # Also retry every other finished task (first passing program at or before
    # retry_solved_after tokens) as a lowest-priority group, hardest-solved
    # first, so idle workers stay busy to the end of the run. Within the
    # solved groups the order is latest first passing program first.
    retry_all: bool = False
    # A retry starts only if the run's generated tokens plus its cap fit.
    run_output_tokens: int = 0
    # Memory guard (arcagi2/memory_guard.py): keep projected live contexts
    # within the KV pool. memory_pool_tokens is filled in at run time from
    # the server's reported KV cache size; 0 leaves the guard off.
    memory_guard: bool = False
    memory_pool_tokens: int = 0
    memory_start_frac: float = 0.78
    memory_resume_frac: float = 0.80
    memory_pause_frac: float = 0.88
    memory_reserve_tokens: int = 16384
    memory_hit_floor: float = 0.70
    memory_hit_panic: float = 0.50
    memory_kv_ceiling: float = 0.93
    # A low hit rate means thrash only when memory is full; at startup all
    # prompts are new and hit ~0 with KV nearly empty.
    memory_hit_kv_floor: float = 0.75
    # 300 s / 1M tokens: on the 11-01 V6 run this paused only during the
    # real collapse (min 167-185); 120 s windows also fired on noise.
    memory_window_seconds: float = 300
    memory_min_window_tokens: int = 1000000
    memory_panic_seconds: float = 60
    memory_review_seconds: float = 15
    # Bounded context (arcagi2/context_trim.py): when a request passes
    # context_trim_at tokens, drop the oldest turns so at most
    # context_trim_keep tokens of history remain; 0 disables.
    context_trim_at: int = 0
    context_trim_keep: int = 0
    seed: int | None = 2026092601
    endpoints: tuple[str, ...] = ()
    model: Model = dataclasses.field(default_factory=Model)
    limits: Limits = dataclasses.field(default_factory=Limits)

    def __post_init__(self):
        if type(self.duplicate_single_prediction) is not bool:
            raise ValueError("duplicate_single_prediction must be boolean")
        if type(self.count_prompt_on_server) is not bool:
            raise ValueError("count_prompt_on_server must be boolean")
        if type(self.tail_retries) is not bool or \
                type(self.retry_all) is not bool or not (
            0 <= self.tail_retry_min_seconds < 43200
        ):
            raise ValueError("invalid tail retry settings")
        if self.tail_retries and (
            self.attempts_per_task != 1 or not self.pacer_steps
        ):
            raise ValueError("tail retries extend one paced attempt per task")
        long_policy = (
            self.continue_after,
            self.retry_solved_after,
            self.run_output_tokens,
        )
        if (
            any(type(x) is not int or x < 0 for x in long_policy)
            or (
                self.continue_after
                and self.retry_solved_after > self.continue_after
            )
        ):
            raise ValueError("invalid long-policy settings")
        if type(self.memory_guard) is not bool or not (
            type(self.memory_pool_tokens) is int and self.memory_pool_tokens >= 0
            and type(self.memory_reserve_tokens) is int
            and self.memory_reserve_tokens > 0
            and type(self.memory_min_window_tokens) is int
            and self.memory_min_window_tokens >= 0
            and 0 < self.memory_start_frac <= self.memory_resume_frac
            < self.memory_pause_frac <= 1
            and 0 <= self.memory_hit_panic <= self.memory_hit_floor <= 1
            and 0 < self.memory_kv_ceiling <= 1
            and 0 <= self.memory_hit_kv_floor <= 1
            and self.memory_window_seconds > 0
            and self.memory_panic_seconds > 0
            and self.memory_review_seconds > 0
        ):
            raise ValueError("invalid memory guard settings")
        trim = (self.context_trim_at, self.context_trim_keep)
        if any(type(x) is not int for x in trim) or not (
            trim == (0, 0)
            or 0 < self.context_trim_keep < self.context_trim_at
            <= self.limits.max_input_tokens
        ):
            raise ValueError("invalid context trim settings")
        if self.admission_levels and (
            tuple(sorted(set(self.admission_levels))) != self.admission_levels
            or self.admission_levels[0] < 1
            or self.admission_levels[-1] > self.workers
        ):
            raise ValueError("admission levels must increase within workers")
        for name in ("workers", "attempts_per_task"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.pacer_steps and (
            tuple(sorted(set(self.pacer_steps), reverse=True))
            != self.pacer_steps
            or any(type(x) is not int or x < 1 for x in self.pacer_steps)
            or self.pacer_steps[0] != self.limits.output_tokens_per_attempt
            or self.limits.output_tokens_per_task
            != self.limits.output_tokens_per_attempt
            # Task ledgers fix their cap at creation: one paced attempt each.
            or self.attempts_per_task != 1
            or not 0 < self.pacer_use <= 1
            or not 0 <= self.pacer_margin_seconds < 43200
        ):
            raise ValueError(
                "pacer steps must decrease from the single attempt's cap"
            )
        if self.seed is not None and (
            type(self.seed) is not int or self.seed < 0
        ):
            raise ValueError("seed must be a nonnegative integer")
        for endpoint in self.endpoints:
            parsed = urllib.parse.urlparse(endpoint)
            if (
                parsed.scheme not in ("http", "https")
                or not parsed.hostname
                or parsed.username
                or parsed.password
                or parsed.query
                or parsed.fragment
            ):
                raise ValueError("endpoint must be an HTTP URL without secrets")

    def to_dict(self) -> dict:
        """Serialize settings with the credential name, never its value."""
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> Config:
        """Parse settings strictly so misspelled keys cannot be ignored."""
        data = dict(data)
        data["model"] = Model(**data.get("model", {}))
        data["limits"] = Limits(**data.get("limits", {}))
        data["endpoints"] = tuple(data.get("endpoints", ()))
        data["admission_levels"] = tuple(data.get("admission_levels", ()))
        data["pacer_steps"] = tuple(data.get("pacer_steps", ()))
        return cls(**data)


def load(path: pathlib.Path | None = None) -> Config:
    """Load the W4 profile or the resolved configuration from the notebook."""
    path = path or pathlib.Path(__file__).with_name("flashnext.json")
    return Config.from_dict(json.loads(path.read_text()))
