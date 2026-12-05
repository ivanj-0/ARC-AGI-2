"""Run Mini and retain candidates independently of selection."""

from __future__ import annotations

import argparse
import ast
import copy
import json
import os
import pathlib
import signal
import time
from collections.abc import Callable

from arcagi2 import backend, budget, config, files, selection, verification
from arcagi2.jail import (
    OUTPUT_BYTES,
    NsJailEnvironment,
    SandboxInfrastructureError,
    write_workspace_text,
)

SYSTEM = """Solve the ARC task using the bash tool in /workspace.
The visible task is below; task.json is also available.
Python, NumPy and SciPy are available.
Create a self-contained solution.py defining solution(grid). Read, edit and run
files as needed. Files persist between commands; Python processes do not.
After a changed solution.py, the controller verifies it in a fresh sandbox and
reports demonstration mismatches. Save a program early, test and repair it.
Infer a general rule; do not hardcode demonstration answers. Use the mismatch
feedback to repair the rule. Avoid rereading unchanged files and redundant work.
All saved versions are retained, including programs that fail demonstrations.
When finished, keep your best work and run the command below. This ends the
attempt even if demonstrations still fail; it does not claim the task is solved.
printf 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\\n'
The marker must be the final nonempty output line of a successful command.
"""


def candidate_feedback(
    records: list[dict], task: dict, current: dict | None = None
) -> str:
    """Describe saved verification without including hidden test targets."""
    if not records:
        return "No solution.py candidate has been saved."
    latest = current if current is not None else records[-1]
    selected = selection.select(task, records)
    lines = [
        f"Current candidate: {latest['candidate_id']}",
        "Selected candidates by test input: "
        + json.dumps(
            [[row["candidate_id"] for row in slots] for slots in selected]
        ),
    ]
    result = latest.get("verification") or {}
    demos = result.get("demos", [])
    lines.append(
        f"Demonstrations exact: {sum(bool(row.get('exact')) for row in demos)}"
        f"/{len(task['train'])}"
    )
    if latest.get("error"):
        lines.append(str(latest["error"])[:500])
    for index, row in enumerate(demos):
        lines.append(
            f"Demo {index + 1}: "
            + ("exact" if row.get("exact") else "mismatch")
            + f"; predicted shape {row.get('predicted_shape')}, "
            f"expected shape {row.get('expected_shape')}; "
            f"wrong cells {row.get('wrong_cell_count')}"
        )
        if row.get("error"):
            lines.append(str(row["error"])[:500])
        if row.get("wrong_cells"):
            lines.append(
                f"Wrong cells [row,col,got,want]: {row['wrong_cells'][:12]}"
            )
        if row.get("required_change_diagnostic"):
            lines.append(
                f"Required changes: {row['required_change_diagnostic']}"
            )
    for index, error in enumerate(result.get("test_errors", [])):
        lines.append(
            f"Test {index + 1}: "
            + (str(error)[:500] if error else "valid grid")
        )
    return "\n".join(lines)


class CodingEnvironment:
    """Execute Mini's Bash tool and capture changed solution files."""

    def __init__(
        self,
        jail: NsJailEnvironment,
        task: dict,
        directory: pathlib.Path,
        factory: Callable,
        max_actions: int,
        number: int,
        completion_check: Callable | None = None,
    ):
        self.jail = jail
        self.task = copy.deepcopy(task)
        self.directory = directory
        self.factory = factory
        self.max_actions = max_actions
        self.number = number
        self.actions = 0
        self.records = []
        self.seen = {}
        self.current = None
        self.current_status = "No solution.py candidate has been saved."
        self.completion_check = completion_check
        self.rejected_completions = 0
        self.nonzero_actions = 0
        # Set by run_attempt: the attempt's generated tokens so far.
        self.output_tokens = None

    def _capture(self) -> str:
        try:
            source = self.jail.read_solution()
        except FileNotFoundError:
            self.current = None
            self.current_status = "Current solution.py is missing."
            return ""
        except (OSError, ValueError) as exc:
            self.current = None
            self.current_status = "Candidate file rejected: " + str(exc)[:500]
            return "\n" + self.current_status
        if source in self.seen:
            restored = self.current is not self.seen[source]
            self.current = self.seen[source]
            if restored:
                self._observe(self.current)
                files.atomic_json(
                    self.directory / "candidates.json", self.records
                )
            return (
                ("\nCurrent source verification:\n" + self._feedback())
                if restored
                else ""
            )
        name = f"candidate_{len(self.records) + 1}.py"
        (self.directory / name).write_text(source)
        record = {
            "candidate_id": f"{self.number}/{len(self.records) + 1}",
            "attempt": self.number,
            "file": name,
            "action": self.actions,
            "output_tokens": self.output_tokens() if self.output_tokens else None,
            "verification": None,
            "source": source,
        }
        self.records.append(record)
        self.seen[source] = record
        self.current = record
        try:
            self._observe(record)
            tree = ast.parse(source)
            if not any(
                isinstance(node, ast.FunctionDef) and node.name == "solution"
                for node in tree.body
            ):
                raise ValueError("define a top-level solution(grid)")
            result = self._verify(record)
            record["verification"] = result
            return "\nFresh verification:\n" + self._feedback()
        except (
            OSError,
            ValueError,
            SyntaxError,
            IndexError,
            KeyError,
            TypeError,
            TimeoutError,
        ) as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
            return "\nCandidate check: " + record["error"][:500]
        except RuntimeError as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, SandboxInfrastructureError):
                self.seen.pop(source, None)
            raise
        finally:
            files.atomic_json(self.directory / "candidates.json", self.records)
            files.immutable_json(
                self.directory / (name + ".receipt.json"), record
            )

    def _observe(self, record: dict) -> None:
        """Record changed program contents without duplicating their source."""
        record["last_observed_ns"] = time.time_ns()
        files.append_jsonl(
            self.directory / "candidate-observations.jsonl",
            {
                "candidate_id": record["candidate_id"],
                "action": self.actions,
                "observed_ns": record["last_observed_ns"],
            },
        )

    def _verify(self, record: dict) -> dict:
        """Retry one safe verifier startup failure, never the model action."""
        for retry in range(2):
            try:
                return verification.verify_program(
                    record["source"], self.task, self.factory
                )
            except verification.VerifierInfrastructureError as exc:
                record.setdefault("verification_failures", []).append(
                    {"error": str(exc), "retryable": exc.retryable}
                )
                if retry or not exc.retryable:
                    raise
        raise AssertionError("verification retry exhausted without a result")

    def _feedback(self) -> str:
        """Describe the current file, independently of saved selection."""
        if self.current is None:
            return self.current_status
        return candidate_feedback(self.records, self.task, self.current)

    def execute(self, action: dict) -> dict:
        """Execute Bash, capture source and honor Mini's finish marker."""
        from minisweagent.exceptions import LimitsExceeded, Submitted

        if self.actions >= self.max_actions:
            raise LimitsExceeded(
                {
                    "role": "exit",
                    "content": "Tool limit",
                    "extra": {"exit_status": "ToolLimit"},
                }
            )
        self.actions += 1
        result = self.jail.execute(action)
        self.nonzero_actions += result["returncode"] != 0
        raw = result["output"]
        feedback = self._capture()
        lines = [line.strip() for line in raw.splitlines() if line.strip()]
        finish = (
            result["returncode"] == 0
            and lines
            and lines[-1] == "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
        )
        rejection = (
            self.completion_check(self.records)
            if (finish and self.completion_check)
            else ""
        )
        if rejection:
            self.rejected_completions += 1
            feedback = "\n" + rejection + "\n" + self._feedback()
        # Reserve observation space for trusted verification feedback.
        suffix = feedback.encode()[:OUTPUT_BYTES]
        result["output"] = (
            raw.encode()[: OUTPUT_BYTES - len(suffix)] + suffix
        ).decode(errors="ignore")
        if finish and not rejection:
            messages = []
            if action.get("tool_call_id"):
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": action["tool_call_id"],
                        "content": (
                            "<returncode>0</returncode>\n" + result["output"]
                        ),
                    }
                )
            messages.append(
                {
                    "role": "exit",
                    "content": "Files saved",
                    "extra": {"exit_status": "Submitted"},
                }
            )
            raise Submitted(*messages)
        return result

    def get_template_vars(self) -> dict:
        """Keep controller environment variables out of prompt templates."""
        return {}

    def serialize(self) -> dict:
        """Include tool and candidate counts in the saved trajectory."""
        return {
            "info": {
                "tool_actions": self.actions,
                "candidates": len(self.records),
                "memory_limit_scope": "per process",
                "rejected_completions": self.rejected_completions,
                "nonzero_actions": self.nonzero_actions,
            }
        }


def run_attempt(
    model,
    task: dict,
    directory: pathlib.Path,
    factory: Callable,
    settings: config.Config,
    *,
    number: int = 1,
    completion_check: Callable | None = None,
    on_finish: Callable | None = None,
) -> dict:
    """Run one independent attempt and retain all fresh verification evidence.

    Args:
        model: Mini-compatible model adapter, including scripted test models.
        task: Visible demonstrations and test inputs without test answers.
        directory: New attempt directory outside the untrusted workspace.
        factory: Construct exploration and fresh-verification jails.
        settings: Model, scheduling and budget configuration.
        number: Independent attempt identity for later selection.
        completion_check: Optional post-execution finish rejection callback.
        on_finish: Optional callback persisting the final observed conversation.

    Returns:
        A terminal receipt. Candidate files are saved even after later errors.
    """
    if any("output" in row for row in task["test"]):
        raise ValueError("test truth cannot enter the agent")
    directory.mkdir(parents=True, exist_ok=False)
    os.environ["MSWEA_GLOBAL_CONFIG_DIR"] = str(directory / "mini-config")
    os.environ["MSWEA_SILENT_STARTUP"] = "1"
    from minisweagent.agents.default import DefaultAgent

    started = time.monotonic()
    result = {"exit_status": "NotStarted"}
    error = None
    env = None
    agent = None
    try:
        with factory() as jail:
            write_workspace_text(jail.workspace, "task.json", json.dumps(task))
            env = CodingEnvironment(
                jail,
                task,
                directory,
                factory,
                settings.limits.tool_calls,
                number,
                completion_check,
            )
            env.output_tokens = lambda: getattr(model, "generated", None)
            if isinstance(model, backend.Model):
                model.solved = lambda: any(
                    selection.demos_pass(row, task) for row in env.records
                )
            agent = DefaultAgent(
                model,
                env,
                system_template=SYSTEM,
                instance_template="{{task}}",
                cost_limit=0,
                step_limit=settings.limits.model_calls,
                wall_time_limit_seconds=(
                    max(1, int(settings.limits.attempt_seconds))
                    if settings.limits.attempt_seconds is not None
                    else 0
                ),
                output_path=directory / "trajectory.json",
            )
            result = agent.run(
                "Task JSON:\n" + json.dumps(task, separators=(",", ":"))
            )
    except BaseException as exc:
        result = {"exit_status": type(exc).__name__}
        error = f"{type(exc).__name__}: {exc}"
        if not isinstance(exc, Exception):
            raise
    finally:
        if agent is not None and on_finish is not None:
            try:
                on_finish(agent.messages)
            except Exception as exc:
                if error is None:
                    result = {"exit_status": "HistoryPersistenceError"}
                    error = f"{type(exc).__name__}: {exc}"
        receipt = {
            **result,
            "error": error,
            "attempt": number,
            "candidates": len(env.records) if env else 0,
            "tool_actions": env.actions if env else 0,
            "rejected_completions": env.rejected_completions if env else 0,
            "nonzero_actions": env.nonzero_actions if env else 0,
            "seconds": time.monotonic() - started,
            "context_trims": getattr(model, "trims", 0),
            "memory_paused_seconds": round(
                getattr(model, "memory_paused_seconds", 0.0), 1
            ),
        }
        files.atomic_json(directory / "receipt.json", receipt)
    return receipt


def main(model_type: type[backend.Model] = backend.Model) -> None:
    """Internal worker entrypoint; the public command is arc2."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=pathlib.Path, required=True)
    args = parser.parse_args()
    job = json.loads(args.job.read_text())
    settings = config.Config.from_dict(job["config"])
    directory = pathlib.Path(job["directory"])
    ledger = budget.TokenBudget(
        pathlib.Path(job["ledger"]),
        settings.limits.input_tokens_per_task,
        settings.limits.output_tokens_per_task,
    )
    deadline = job["deadline"]

    class GlobalCutoff(TimeoutError):
        """The notebook solve deadline ended this agent."""

    def cancel(*_args):
        raise GlobalCutoff("global solve cutoff reached")

    signal.signal(signal.SIGTERM, cancel)
    signal.signal(signal.SIGINT, cancel)
    model = model_type(
        job["endpoint"],
        settings,
        directory,
        seed=(settings.seed + job["number"] - 1)
        if settings.seed is not None
        else None,
        deadline=deadline,
        ledger=ledger,
        number=job["number"],
    )

    def factory():
        return NsJailEnvironment(
            pathlib.Path(job["nsjail"]),
            pathlib.Path(job["runtime"]),
            deadline=deadline,
            journal=directory / "executions.jsonl",
            memory_mib=settings.limits.memory_mib,
            command_seconds=settings.limits.command_seconds,
        )

    run_attempt(
        model, job["task"], directory, factory, settings, number=job["number"]
    )


if __name__ == "__main__":
    main()
