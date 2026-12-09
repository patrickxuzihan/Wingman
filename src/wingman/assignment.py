"""Minimum-cost one-to-one assignment (Hungarian algorithm) and gated matching.

The matrices here are small (a handful of drones per frame), so a plain O(n^2 m)
implementation is enough and avoids a SciPy dependency.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

IntArray = NDArray[np.int_]


def linear_sum_assignment(cost: ArrayLike) -> tuple[IntArray, IntArray]:
    """Rows and columns of a minimum-cost assignment of size min(n_rows, n_cols).

    Same contract as ``scipy.optimize.linear_sum_assignment`` for finite costs: the
    returned row indices are sorted.
    """
    c = np.asarray(cost, dtype=float)
    if c.ndim != 2:
        raise ValueError("cost must be a 2D matrix")
    if c.size == 0:
        empty = np.zeros(0, dtype=int)
        return empty, empty
    if not np.all(np.isfinite(c)):
        raise ValueError("cost must be finite")

    transposed = c.shape[0] > c.shape[1]
    if transposed:
        c = c.T
    n, m = c.shape

    # Potentials u (rows) and v (columns); column 0 is a virtual start column.
    u = np.zeros(n + 1)
    v = np.zeros(m + 1)
    row_of_col = np.zeros(m + 1, dtype=int)  # 1-based row assigned to each column, 0 = none
    way = np.zeros(m + 1, dtype=int)

    for i in range(1, n + 1):
        row_of_col[0] = i
        j0 = 0
        min_slack = np.full(m + 1, np.inf)
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = row_of_col[j0]
            delta = np.inf
            j1 = 0
            for j in range(1, m + 1):
                if used[j]:
                    continue
                slack = c[i0 - 1, j - 1] - u[i0] - v[j]
                if slack < min_slack[j]:
                    min_slack[j] = slack
                    way[j] = j0
                if min_slack[j] < delta:
                    delta = min_slack[j]
                    j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[row_of_col[j]] += delta
                    v[j] -= delta
                else:
                    min_slack[j] -= delta
            j0 = j1
            if row_of_col[j0] == 0:
                break
        while True:
            j1 = way[j0]
            row_of_col[j0] = row_of_col[j1]
            j0 = j1
            if j0 == 0:
                break

    cols = np.flatnonzero(row_of_col[1:]) + 1
    rows = row_of_col[cols] - 1
    cols = cols - 1
    if transposed:
        rows, cols = cols, rows
    order = np.argsort(rows, kind="stable")
    return rows[order].astype(int), cols[order].astype(int)


def match_with_gate(cost: ArrayLike, feasible: ArrayLike) -> list[tuple[int, int]]:
    """One-to-one matches that only use feasible pairs.

    Among all assignments, first maximise the number of feasible pairs, then minimise
    their total cost. Costs must be non-negative.
    """
    c = np.asarray(cost, dtype=float)
    ok = np.asarray(feasible, dtype=bool)
    if c.shape != ok.shape or c.ndim != 2:
        raise ValueError("cost and feasible must be 2D arrays of the same shape")
    if c.size == 0 or not ok.any():
        return []
    if np.any(c[ok] < 0) or not np.all(np.isfinite(c[ok])):
        raise ValueError("feasible costs must be finite and non-negative")
    # Any assignment that uses one more feasible pair is cheaper than one that doesn't.
    big = float(c[ok].sum()) + 1.0
    rows, cols = linear_sum_assignment(np.where(ok, c, big))
    return [(int(r), int(k)) for r, k in zip(rows, cols, strict=True) if ok[r, k]]
