"""Exact strict halfspaces in homogeneous simplex coordinates."""
from collections.abc import Sequence

from joint import clip


def dot(first: Sequence[int], second: Sequence[int]) -> int:
    return sum(a * b for a, b in zip(first, second, strict=True))


def strict_region(poly, rows, first_bit):
    """Clip to the closure, then return its vertices and a strictly feasible point."""
    for i, row in enumerate(rows):
        poly = clip(poly, row, 1 << (first_bit + i))
        if not poly:
            return None

    # Each strict form is nonnegative throughout this polytope. A sum
    # of vertices witnessing slack separately has positive slack in all
    # forms, and represents a valid point after normalization.
    positive = [None] * len(rows)
    for weight, _ in poly:
        slacks = [dot(weight, row) > 0 for row in rows]
        if all(slacks):
            return poly, weight
        for i, slack in enumerate(slacks):
            if slack:
                positive[i] = weight
    if all(point is not None for point in positive):
        return poly, tuple(map(sum, zip(*positive)))
    return None
