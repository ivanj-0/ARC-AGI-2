"""Read visible challenges and maintain the two-slot submission contract."""

from __future__ import annotations

import copy
import json
import pathlib

from arcagi2 import puzzle


def load_challenges(path: str | pathlib.Path) -> dict:
    """Read the competition attachment and reject malformed or hidden truth."""
    path = pathlib.Path(path)
    tasks = json.loads(path.read_text())
    if not isinstance(tasks, dict) or not tasks:
        raise ValueError("empty or malformed ARC challenge mapping")
    for task_id, task in tasks.items():
        if (
            not isinstance(task_id, str)
            or len(task_id) != 8
            or not isinstance(task, dict)
        ):
            raise ValueError("invalid task ID or task body")
        if (
            set(task) != {"train", "test"}
            or not task["train"]
            or not task["test"]
        ):
            raise ValueError(f"invalid task structure: {task_id}")
        for example in task["train"]:
            if set(example) != {"input", "output"} or not all(
                puzzle.valid_grid(example[k]) for k in ("input", "output")
            ):
                raise ValueError(f"invalid visible demonstration: {task_id}")
        for example in task["test"]:
            if set(example) != {"input"} or not puzzle.valid_grid(
                example["input"]
            ):
                raise ValueError(
                    f"test truth or malformed test input: {task_id}"
                )
    return tasks


def fallback_submission(challenges: dict) -> dict:
    # A valid grid is mandatory for both slots. Input-copy is a disclosed
    # fallback, never counted as a model-generated answer in receipts.
    """Initialize both answer slots with independent copies of test inputs."""
    return {
        task_id: [
            {
                "attempt_1": copy.deepcopy(row["input"]),
                "attempt_2": copy.deepcopy(row["input"]),
            }
            for row in task["test"]
        ]
        for task_id, task in challenges.items()
    }


def validate_submission(challenges: dict, submission: dict) -> None:
    """Require every test output and exactly two valid answer slots."""
    if set(submission) != set(challenges):
        raise ValueError("submission task IDs differ from challenge")
    for task_id, task in challenges.items():
        rows = submission[task_id]
        if not isinstance(rows, list) or len(rows) != len(task["test"]):
            raise ValueError(f"test cardinality differs: {task_id}")
        for row in rows:
            if not isinstance(row, dict) or set(row) != {
                "attempt_1",
                "attempt_2",
            }:
                raise ValueError(f"two answer slots required: {task_id}")
            if not all(
                puzzle.valid_grid(row[key])
                for key in ("attempt_1", "attempt_2")
            ):
                raise ValueError(f"invalid ARC output grid: {task_id}")


def build(
    tasks: dict, selected: dict, *, duplicate_single: bool = False
) -> tuple[dict, dict]:
    """Convert selected predictions to Kaggle slots and explicit provenance.

    Selection may inspect any number of attempts. Only this writer owns the
    competition requirement of exactly two answer slots per test input.
    """
    output = fallback_submission(tasks)
    provenance = {
        task_id: [
            {
                "attempt_1": {"source": "input_copy_fallback"},
                "attempt_2": {"source": "input_copy_fallback"},
            }
            for _ in task["test"]
        ]
        for task_id, task in tasks.items()
    }
    for task_id, per_test in selected.items():
        for index, rows in enumerate(per_test):
            for number, row in enumerate(rows[:2], 1):
                slot = f"attempt_{number}"
                output[task_id][index][slot] = copy.deepcopy(row["grid"])
                provenance[task_id][index][slot] = {
                    "source": "model_candidate_fresh_audited",
                    **{
                        key: value
                        for key, value in row.items()
                        if key != "grid"
                    },
                }
            if duplicate_single and len(rows) == 1:
                output[task_id][index]["attempt_2"] = copy.deepcopy(
                    output[task_id][index]["attempt_1"]
                )
                provenance[task_id][index]["attempt_2"] = {
                    **provenance[task_id][index]["attempt_1"],
                    "duplicate_of": "attempt_1",
                }
    validate_submission(tasks, output)
    return output, provenance
