"""Benchmark engine: real measurements with time.perf_counter(), complexity fitting and CSV export."""
from __future__ import annotations
import csv
import io
import math
import statistics
import time
from typing import Callable, Iterable

import numpy as np

from ..analysis.growth import MODELS
from .suites import SUITES


def time_call(fn: Callable, repeats: int = 3) -> list[float]:
    """Run fn() `repeats` times, returning each wall-clock duration in seconds (perf_counter)."""
    out = []
    for _ in range(max(1, repeats)):
        t0 = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t0)
    return out


def run_benchmarks(suite_names: Iterable[str], sizes: list[int] | None = None, repeats: int = 3, seed: int = 0,
                   time_limit_s: float = 2.0, progress: Callable[[str, int], None] | None = None) -> list[dict]:
    """Measure the selected suites.

    sizes       : optional override of each suite's default sizes. Sizes above suite.max_n are skipped; if none
                  remain the suite's own safe default sizes are used (protects exponential algorithms).
    time_limit_s: once one measurement's median exceeds this, larger sizes of that suite are skipped.
    Returns a list of row dicts (one per suite x size)."""
    rows = []
    for name in suite_names:
        if name not in SUITES:
            raise KeyError(f"unknown benchmark suite: {name}")
        s = SUITES[name]
        wanted = sorted({n for n in (sizes or s.default_sizes) if 1 <= n <= s.max_n})
        if not wanted:                       # override too large for a capped (e.g. exponential) suite
            wanted = sorted(s.default_sizes)  # fall back to its safe default sizes
        for n in wanted:
            if progress:
                progress(name, n)
            payload = s.setup(n, seed)
            times = time_call(lambda: s.run(payload), repeats)
            med = statistics.median(times)
            rows.append(dict(category=s.category, algorithm=name, n=n, repeats=len(times), seed=seed,
                             min_s=min(times), mean_s=statistics.fmean(times), median_s=med, max_s=max(times),
                             std_s=statistics.pstdev(times) if len(times) > 1 else 0.0,
                             expected_complexity=s.complexity))
            if med > time_limit_s:
                break
    return rows


def empirical_exponent(ns, ts) -> float | None:
    """Slope of log(time) vs log(n): ~1 linear, ~2 quadratic. Needs >= 2 positive points."""
    pts = [(math.log(n), math.log(t)) for n, t in zip(ns, ts) if n > 0 and t > 0]
    if len(pts) < 2:
        return None
    x, y = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    return float(np.polyfit(x, y, 1)[0])


def fit_model(ns, ts, model: str) -> dict:
    """Least-squares fit t ≈ c·f(n) in log space. Returns constant c and RMS log-error (lower = better)."""
    f = MODELS[model]
    pairs = [(n, t) for n, t in zip(ns, ts) if t > 0 and math.isfinite(f(n)) and f(n) > 0]
    if not pairs:
        return dict(model=model, c=None, rms_log_error=math.inf)
    logs = np.array([math.log(t) - math.log(f(n)) for n, t in pairs])
    log_c = float(logs.mean())
    return dict(model=model, c=math.exp(log_c), rms_log_error=float(np.sqrt(((logs - log_c) ** 2).mean())))


def best_fit_model(ns, ts, candidates: list[str] | None = None) -> dict:
    """Which growth model explains the measurements best? (Small data sets can be ambiguous: report honestly.)"""
    cands = candidates or ["O(log n)", "O(n)", "O(n log n)", "O(n^2)", "O(n^3)", "O(2^n)"]
    fits = sorted((fit_model(ns, ts, m) for m in cands), key=lambda d: d["rms_log_error"])
    return dict(best=fits[0], ranking=fits)


def summarize_fits(rows: list[dict]) -> list[dict]:
    """Per algorithm: expected complexity, empirical exponent, best-fit model."""
    out = []
    for alg in dict.fromkeys(r["algorithm"] for r in rows):
        rs = sorted((r for r in rows if r["algorithm"] == alg), key=lambda r: r["n"])
        ns, ts = [r["n"] for r in rs], [r["median_s"] for r in rs]
        exp_c = rs[0]["expected_complexity"]
        e = empirical_exponent(ns, ts) if len(rs) >= 2 else None
        best = best_fit_model(ns, ts)["best"]["model"] if len(rs) >= 3 else None
        out.append(dict(algorithm=alg, expected=exp_c, empirical_exponent=e, best_fit=best, points=len(rs)))
    return out


def rows_to_csv(rows: list[dict]) -> str:
    if not rows:
        return ""
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def export_csv(rows: list[dict], path: str) -> str:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        fh.write(rows_to_csv(rows))
    return path
