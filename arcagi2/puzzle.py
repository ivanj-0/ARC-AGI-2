"""Validate ARC prediction grids in the trusted controller."""

from __future__ import annotations


def valid_grid(grid: object) -> bool:
    """Check ARC dimensions and integer colors, rejecting booleans."""
    return bool(
        isinstance(grid, list)
        and 1 <= len(grid) <= 30
        and isinstance(grid[0], list)
        and 1 <= len(grid[0]) <= 30
        and all(
            isinstance(row, list)
            and len(row) == len(grid[0])
            and all(type(cell) is int and 0 <= cell <= 9 for cell in row)
            for row in grid
        )
    )
