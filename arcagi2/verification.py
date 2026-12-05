"""Execute candidate programs in fresh jails and score in the controller."""

from __future__ import annotations

import json
import pathlib
from collections.abc import Callable
from typing import Any

from arcagi2 import puzzle as puzzle_utils
from arcagi2.jail import (
    NsJailEnvironment,
    SandboxInfrastructureError,
    write_workspace_text,
)

VERIFIER_STARTED = "ARC2_VERIFIER_STARTED_V1"
RESULT_PREFIX = "ARC2_VERIFIER_RESULT_V1 "


class VerifierInfrastructureError(SandboxInfrastructureError):
    """The trusted verifier could not start or prepare its workspace."""

    def __init__(self, message: str, *, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable


def _write_script(workspace: pathlib.Path, name: str, text: str) -> None:
    """Classify trusted file failures before any candidate code is launched."""
    try:
        write_workspace_text(workspace, name, text)
    except SandboxInfrastructureError as exc:
        raise VerifierInfrastructureError(
            f"cannot write trusted verifier file {name}: {exc}", retryable=True
        ) from exc


def verifier_code(puzzle: dict[str, Any]) -> str:
    """Build an input-only execution cell; score targets in the controller."""
    # The generated-code worker receives inputs only. Canonical visible demo
    # targets stay in the trusted controller, which computes every score.
    inputs = [one["input"] for one in puzzle["train"]] + [
        one["input"] for one in puzzle["test"]
    ]
    return f"""import copy as _copy
import json as _json
import numpy as _np

_inputs = {inputs!r}

def _clean(value):
    if hasattr(value, "tolist"):
        value = value.tolist()
    if not isinstance(value, list) or not 1 <= len(value) <= 30:
        raise TypeError("output is not a non-empty 2D grid")
    width = None
    result = []
    for row in value:
        if not isinstance(row, list) or not 1 <= len(row) <= 30:
            raise TypeError("output row is not a non-empty list")
        if width is None:
            width = len(row)
        if len(row) != width:
            raise TypeError("output grid is ragged")
        cleaned = []
        for item in row:
            if isinstance(item, _np.integer):
                item = int(item)
            if type(item) is not int or not 0 <= item <= 9:
                raise TypeError("output contains a non-color value")
            cleaned.append(item)
        result.append(cleaned)
    return result

for _index, _input in enumerate(_inputs):
    try:
        _result = {{
            "grid": _clean(solution(_copy.deepcopy(_input))), "error": None
        }}
    except Exception as _error:
        _result = {{
            "grid": None, "error": type(_error).__name__ + ": " + str(_error)
        }}
    print({RESULT_PREFIX!r} + _json.dumps({{"index": _index, **_result}}),
          flush=True)

"""


def score_outputs(
    puzzle: dict[str, Any], rows: list[dict[str, Any]]
) -> dict[str, Any]:
    """Compare worker-produced grids with trusted, canonical demo targets."""

    train = puzzle["train"]
    if len(rows) != len(train) + len(puzzle["test"]):
        raise ValueError("worker returned the wrong number of grids")
    demos = []
    for example, row in zip(train, rows):
        predicted, error = row.get("grid"), row.get("error")
        expected = example["output"]
        if error or not puzzle_utils.valid_grid(predicted):
            demos.append(
                {
                    "exact": False,
                    "score": 0.0,
                    "wrong_cells": [],
                    "error": str(error or "invalid ARC grid"),
                    "predicted_shape": None,
                    "expected_shape": [len(expected), len(expected[0])],
                    "wrong_cell_count": None,
                    "required_change_diagnostic": None,
                }
            )
            continue
        shape_ok = len(predicted) == len(expected) and len(predicted[0]) == len(
            expected[0]
        )
        wrong = []
        wrong_count = 0
        change_diagnostic = None
        if shape_ok:
            for r, (pred_row, exp_row) in enumerate(zip(predicted, expected)):
                for c, (got, want) in enumerate(zip(pred_row, exp_row)):
                    if got != want:
                        wrong_count += 1
                        if len(wrong) < 50:
                            wrong.append([r, c, got, want])
            score = 1 - wrong_count / (len(expected) * len(expected[0]))
            input_grid = example["input"]
            if len(input_grid) == len(expected) and len(input_grid[0]) == len(
                expected[0]
            ):
                required = correct = broken = 0
                for input_row, exp_row, pred_row in zip(
                    input_grid, expected, predicted
                ):
                    for original, want, got in zip(
                        input_row, exp_row, pred_row
                    ):
                        required += original != want
                        correct += original != want and got == want
                        broken += original == want and got != want
                change_diagnostic = {
                    "required_changes_total": required,
                    "required_changes_correct": correct,
                    "required_changes_missing": required - correct,
                    "previously_correct_cells_broken": broken,
                }
        else:
            score = 0.0
        demos.append(
            {
                "exact": predicted == expected,
                "score": score,
                "predicted_shape": [len(predicted), len(predicted[0])],
                "expected_shape": [len(expected), len(expected[0])],
                "wrong_cells": wrong,
                "wrong_cell_count": wrong_count if shape_ok else None,
                "required_change_diagnostic": change_diagnostic,
                "error": None,
            }
        )
    tests = [
        row.get("grid") if puzzle_utils.valid_grid(row.get("grid")) else None
        for row in rows[len(train) :]
    ]
    test_errors = [
        str(row.get("error") or "invalid ARC grid") if grid is None else None
        for row, grid in zip(rows[len(train) :], tests)
    ]
    return {"demos": demos, "tests": tests, "test_errors": test_errors}


def verify_program(
    program: str,
    task: dict,
    factory: Callable[[], NsJailEnvironment],
) -> dict:
    """Execute only input data in a clean jail; compare demo targets outside.

    Args:
        program: Complete standalone Python source defining solution(grid).
        task: Visible demonstrations and test inputs, without test answers.
        factory: Construct a separate jail with the remaining attempt deadline.

    Returns:
        Demonstration scores, test predictions and per-input execution errors.

    Raises:
        SandboxInfrastructureError: Trusted file setup or cleanup failed.
        VerifierInfrastructureError: The trusted verifier could not start.
        ValueError: Candidate execution failed or test answers were supplied.
    """
    if any("output" in row for row in task["test"]):
        raise ValueError("test truth cannot enter the verifier")
    try:
        environment = factory()
    except TimeoutError:
        raise
    except OSError as exc:
        raise VerifierInfrastructureError(
            f"cannot prepare trusted verifier: {exc}"
        ) from exc
    with environment as fresh:
        _write_script(fresh.workspace, "candidate.py", program)
        script = (
            "import importlib.util\nimport pathlib\nimport sys\n"
            "_path = pathlib.Path(__file__).with_name('candidate.py')\n"
            "_path.read_bytes()\n"
            f"print({VERIFIER_STARTED!r}, flush=True)\n"
            "_spec = importlib.util.spec_from_file_location("
            "'arc_candidate', _path)\n"
            "_module = importlib.util.module_from_spec(_spec)\n"
            "sys.modules[_spec.name] = _module\n"
            "_spec.loader.exec_module(_module)\n"
            "solution = _module.solution\n\n" + verifier_code(task)
        )
        _write_script(fresh.workspace, "verify.py", script)
        try:
            result = fresh.execute(
                {"command": "python -I /workspace/verify.py"}
            )
        except OSError as exc:
            raise VerifierInfrastructureError(
                f"trusted verifier launch failed: {exc}"
            ) from exc
        if result.get("cleanup_verified") is False:
            raise VerifierInfrastructureError(
                "trusted verifier descendant cleanup was not confirmed"
            )
        if (
            result.get("reason", "completed") == "completed"
            and VERIFIER_STARTED not in result["output"].splitlines()
        ):
            raise VerifierInfrastructureError(
                "trusted verifier did not start: " + result["output"][-250:],
                retryable=result.get("cleanup_verified") is True,
            )
        stop_reason = result.get("reason", "completed")
        if stop_reason == "completed" and result["returncode"]:
            stop_reason = "process_exit"
        interrupted = result.get("cleanup_verified") is True and (
            stop_reason in {"timeout", "output_limit", "process_exit"}
        )
        rows = []
        lines = result["output"].splitlines()
        for index, line in enumerate(lines):
            if line.startswith(RESULT_PREFIX):
                try:
                    row = json.loads(line[len(RESULT_PREFIX) :])
                except json.JSONDecodeError:
                    if interrupted and index == len(lines) - 1:
                        break  # A truncated final record is unfinished work.
                    raise
                if row.pop("index") != len(rows):
                    raise ValueError("verifier result order differs")
                rows.append(row)
        expected = len(task["train"]) + len(task["test"])
        if len(rows) > expected:
            raise ValueError("verifier returned extra results")
        if interrupted and rows:
            rows += [
                {"grid": None, "error": "unfinished: " + stop_reason}
                for _ in range(expected - len(rows))
            ]
        elif (
            result["returncode"]
            or result.get("exception_info")
            or len(rows) != expected
        ):
            raise ValueError(
                "fresh execution failed: "
                f"returncode={result['returncode']}; "
                f"reason={result.get('reason', 'unknown')}; "
                f"seconds={result.get('seconds', 'unknown')}; "
                f"exception={str(result.get('exception_info', ''))[:150]}; "
                f"output={result['output'][-250:]}"
            )
        verified = score_outputs(task, rows)
        if interrupted:
            verified["execution"] = {
                "reason": stop_reason,
                "returncode": result["returncode"],
                "seconds": result.get("seconds"),
            }
        return verified
