"""Parallel computing models (theory helpers)."""
from __future__ import annotations
import os

MODELS = {
    "Flynn: SISD": "Single instruction, single data - classic sequential CPU core.",
    "Flynn: SIMD": "One instruction applied to many data items at once (vector units, GPUs, NumPy).",
    "Flynn: MISD": "Multiple instructions on one data stream - rare (fault-tolerant pipelines).",
    "Flynn: MIMD": "Independent processors running different instructions on different data (multicore, clusters).",
    "Shared memory (PRAM-like)": "Threads share one address space; fast communication but needs locks/atomics. "
                                 "Python threads are limited by the GIL for CPU-bound work.",
    "Message passing / distributed memory": "Workers own private memory and exchange messages (processes, MPI, MapReduce).",
    "Data parallelism": "Same operation on different chunks of data (the shipment-chunk demo).",
    "Task parallelism": "Different operations run concurrently on the same or different data.",
}


def amdahl_speedup(parallel_fraction: float, workers: int) -> float:
    """S = 1 / ((1 - p) + p / n). Upper bound with a fixed problem size."""
    if not 0 <= parallel_fraction <= 1:
        raise ValueError("parallel_fraction must be in [0, 1]")
    if workers < 1:
        raise ValueError("workers must be >= 1")
    return 1.0 / ((1 - parallel_fraction) + parallel_fraction / workers)


def gustafson_speedup(parallel_fraction: float, workers: int) -> float:
    """Scaled speedup S = (1 - p) + p * n when the problem grows with the worker count."""
    return (1 - parallel_fraction) + parallel_fraction * workers


def speedup_with_overhead(work_seconds: float, workers: int, overhead_seconds: float, parallel_fraction: float = 1.0):
    """Toy model: T_par = serial + parallel/n + overhead. Shows why small workloads do not speed up."""
    serial = work_seconds * (1 - parallel_fraction)
    t_par = serial + work_seconds * parallel_fraction / workers + overhead_seconds
    return work_seconds / t_par


def cpu_count() -> int:
    return os.cpu_count() or 1
