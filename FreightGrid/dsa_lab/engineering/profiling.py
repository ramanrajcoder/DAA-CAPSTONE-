"""Profiling helpers: wall-clock time, peak memory (tracemalloc) and a cProfile hot-spot table.

All numbers come from real execution of the callable that is passed in.
"""
from __future__ import annotations

import cProfile
import io
import pstats
import time
import tracemalloc
from typing import Any, Callable, Dict, List, Sequence


def profile_callable(func: Callable[..., Any], *args: Any, repeats: int = 3, top: int = 8, **kwargs: Any) -> Dict[str, Any]:
    """Run ``func`` and report best/median wall time, peak traced memory and the top cProfile entries."""
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    times: List[float] = []
    result = None
    for _ in range(repeats):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        times.append(time.perf_counter() - start)
    ordered = sorted(times)  # tiny list of timings; this is measurement code, not an algorithm core
    tracemalloc.start()
    try:
        func(*args, **kwargs)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    profiler = cProfile.Profile()
    profiler.enable()
    func(*args, **kwargs)
    profiler.disable()
    stream = io.StringIO()
    stats = pstats.Stats(profiler, stream=stream).sort_stats("cumulative")
    rows = []
    for (filename, line, name), (cc, nc, tt, ct, _callers) in stats.stats.items():  # type: ignore[attr-defined]
        rows.append({"function": f"{name} ({filename.split('/')[-1]}:{line})", "calls": nc,
                     "total_s": round(tt, 6), "cumulative_s": round(ct, 6)})
    rows.sort(key=lambda r: -r["cumulative_s"])
    return {"result": result, "best_s": ordered[0], "median_s": ordered[len(ordered) // 2],
            "peak_memory_kb": round(peak / 1024, 1), "hot_spots": rows[:top], "repeats": repeats}


def compare_implementations(implementations: Dict[str, Callable[..., Any]], make_input: Callable[[int], Sequence[Any]],
                            sizes: Sequence[int], repeats: int = 3) -> List[Dict[str, Any]]:
    """Time several implementations on the same inputs; also checks that all return equal results."""
    rows: List[Dict[str, Any]] = []
    for n in sizes:
        data = make_input(n)
        reference = None
        for name, func in implementations.items():
            best = float("inf")
            outcome = None
            for _ in range(repeats):
                start = time.perf_counter()
                outcome = func(data)
                best = min(best, time.perf_counter() - start)
            if reference is None:
                reference = outcome
            rows.append({"implementation": name, "n": n, "seconds": best, "same_result": outcome == reference})
    return rows
