"""Timing budgets for speed tests that don't flake when the whole suite loads the machine."""

import time


def best_time(fn, runs: int = 3):
    """(fn's last result, the fastest of `runs` timed calls in seconds)."""
    best, out = float("inf"), None
    for _ in range(runs):
        t = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t)
    return out, best
