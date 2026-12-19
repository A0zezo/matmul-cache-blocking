"""Matrix multiplication three ways, to measure what cache blocking actually buys.

naive      triple Python loop, the textbook definition, useful only as a correctness reference
plain_dot  numpy's dot, which calls a blocked BLAS kernel already
blocked    numpy, but looping over square tiles so each tile fits in cache

The point of the measurement is to check the usual claim rather than repeat it: on top of BLAS there
is nothing left for hand-written blocking to win, and the numbers in the demo show that.
"""
from __future__ import annotations

import numpy as np


def _check(a: np.ndarray, b: np.ndarray) -> None:
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("both arguments must be two-dimensional")
    if a.shape[1] != b.shape[0]:
        raise ValueError(f"shapes {a.shape} and {b.shape} do not multiply")


def naive(a, b):
    """Row-by-column accumulation in pure Python."""
    left = np.asarray(a, dtype=float)
    right = np.asarray(b, dtype=float)
    _check(left, right)
    rows, shared, cols = left.shape[0], left.shape[1], right.shape[1]
    out = [[0.0] * cols for _ in range(rows)]
    for i in range(rows):
        row_out = out[i]
        row_left = left[i]
        for k in range(shared):
            factor = row_left[k]
            if factor == 0.0:
                continue
            row_right = right[k]
            for j in range(cols):
                row_out[j] += factor * row_right[j]
    return np.array(out)


def plain_dot(a, b):
    left = np.asarray(a, dtype=float)
    right = np.asarray(b, dtype=float)
    _check(left, right)
    return left @ right


def blocked(a, b, block: int = 64):
    """Same result as plain_dot, computed one square tile at a time."""
    left = np.asarray(a, dtype=float)
    right = np.asarray(b, dtype=float)
    _check(left, right)
    if block < 1:
        raise ValueError("block must be at least 1")
    rows, shared, cols = left.shape[0], left.shape[1], right.shape[1]
    out = np.zeros((rows, cols), dtype=float)
    for i0 in range(0, rows, block):
        i1 = min(i0 + block, rows)
        for k0 in range(0, shared, block):
            k1 = min(k0 + block, shared)
            left_tile = left[i0:i1, k0:k1]
            for j0 in range(0, cols, block):
                j1 = min(j0 + block, cols)
                out[i0:i1, j0:j1] += left_tile @ right[k0:k1, j0:j1]
    return out
