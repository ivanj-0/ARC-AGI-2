"""Choose distinct checked predictions without discarding saved programs.

Rank by exact demonstration matches, then most recently observed source.
Among equal demo counts, a later slot prefers an attempt not yet used, so
two attempts that both pass their demonstrations supply one guess each.
There is no weighted ranking, voting, or use of test answers.
"""

from __future__ import annotations

from arcagi2 import puzzle

POLICY = "exact-demo-count-latest-observation-v2"


def demos_pass(candidate: dict, task: dict) -> bool:
    """Report demonstration fit separately from test execution validity."""
    demos = (candidate.get("verification") or {}).get("demos", [])
    return bool(
        demos
        and len(demos) == len(task["train"])
        and all(row.get("exact") is True for row in demos)
    )


def demo_count(candidate: dict) -> int:
    """Number of exactly matched demonstrations."""
    demos = (candidate.get("verification") or {}).get("demos", [])
    return sum(row.get("exact") is True for row in demos)


def eligible(candidate: dict, task: dict) -> bool:
    """Report the historical all-demo/all-test status, not selection access."""
    result = candidate.get("verification") or {}
    tests = result.get("tests", [])
    return bool(
        demos_pass(candidate, task)
        and len(tests) == len(task["test"])
        and all(puzzle.valid_grid(grid) for grid in tests)
    )


def select(
    task: dict, candidates: list[dict], count: int = 2
) -> list[list[dict]]:
    """Fill distinct slots by exact demo count, then latest observation.

    All saved candidates remain in their bank. A candidate can supply a valid
    grid here even when demonstrations or another test input fail. Capture
    observations break equal-score ties, including restored program contents.
    Historical banks without observations retain their capture-order ties.
    """
    if count < 1:
        raise ValueError("selection count must be positive")
    ranked = sorted(
        enumerate(candidates),
        key=lambda item: (
            demo_count(item[1]),
            item[1].get("last_observed_ns", item[0]),
            item[0],
        ),
        reverse=True,
    )
    output = []
    for index in range(len(task["test"])):
        available = []
        for _, row in ranked:
            tests = (row.get("verification") or {}).get("tests", [])
            if len(tests) == len(task["test"]) and puzzle.valid_grid(
                tests[index]
            ):
                available.append(row)
        chosen = []
        while available and len(chosen) < count:
            used = {row["attempt"] for row in chosen}
            # max keeps the first of equals, so ranking order breaks ties.
            best = max(
                available,
                key=lambda row: (demo_count(row), row["attempt"] not in used),
            )
            chosen.append(best)
            grid = best["verification"]["tests"][index]
            available = [
                row
                for row in available
                if row["verification"]["tests"][index] != grid
            ]
        output.append(
            [
                {
                    "grid": row["verification"]["tests"][index],
                    "attempt": row["attempt"],
                    "candidate_id": row["candidate_id"],
                    "file": row["file"],
                    "demo_perfect": demos_pass(row, task),
                    "source": "model_candidate_fresh_audited"
                    if demos_pass(row, task)
                    else "model_candidate_partial_demo",
                    "selector": POLICY,
                }
                for row in chosen
            ]
        )
    return output
