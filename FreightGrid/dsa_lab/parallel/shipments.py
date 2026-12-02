"""Synthetic shipment records and chunk-based processing (sequential vs parallel).

Records contain only operational attributes (lane, weight in kg, volume in m^3, priority class).
There are no monetary fields of any kind.
"""
from __future__ import annotations
import random
import time
from collections import defaultdict
from .mapreduce import chunk_list, make_pool

HUBS = ["DEL", "BOM", "BLR", "MAA", "CCU", "HYD", "AMD", "PNQ", "JAI", "LKO"]
PRIORITY = ["standard", "express", "deferred"]


def generate_shipments(n: int, seed: int | None = None) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        o, d = rng.sample(HUBS, 2)
        rows.append(dict(shipment_id=f"S{i:07d}", origin=o, destination=d,
                         weight_kg=round(rng.uniform(1, 500), 1), volume_m3=round(rng.uniform(0.01, 3.0), 3),
                         priority=rng.choice(PRIORITY)))
    return rows


def _checksum(row, work_factor: int) -> int:
    """Deliberately CPU-bound busy-work so that parallel speedup becomes measurable."""
    h = 2166136261
    s = row["shipment_id"]
    for _ in range(work_factor):
        for ch in s:
            h = ((h ^ ord(ch)) * 16777619) & 0xFFFFFFFF
    return h


def summarize_chunk(args):
    """Worker: per-lane count / total weight / total volume + checksum over one chunk."""
    chunk, work_factor = args
    lanes = defaultdict(lambda: [0, 0.0, 0.0])
    check = 0
    for r in chunk:
        rec = lanes[(r["origin"], r["destination"])]
        rec[0] += 1
        rec[1] += r["weight_kg"]
        rec[2] += r["volume_m3"]
        if work_factor:
            check ^= _checksum(r, work_factor)
    return dict(lanes), check


def merge_summaries(parts):
    lanes, check = defaultdict(lambda: [0, 0.0, 0.0]), 0
    for part_lanes, part_check in parts:
        check ^= part_check
        for k, (c, w, v) in part_lanes.items():
            tgt = lanes[k]
            tgt[0] += c; tgt[1] += w; tgt[2] += v
    return {k: dict(shipments=c, total_weight_kg=round(w, 3), total_volume_m3=round(v, 4))
            for k, (c, w, v) in lanes.items()}, check


def process_sequential(shipments, work_factor: int = 0):
    return merge_summaries([summarize_chunk((shipments, work_factor))]) if shipments else ({}, 0)


def process_parallel(shipments, workers: int = 2, work_factor: int = 0, n_chunks: int | None = None):
    if not shipments:
        return {}, 0
    chunks = chunk_list(shipments, n_chunks or workers)
    with make_pool(workers) as ex:
        parts = list(ex.map(summarize_chunk, [(c, work_factor) for c in chunks]))
    return merge_summaries(parts)


def compare_sequential_parallel(n: int = 20000, workers: int = 2, work_factor: int = 0, seed: int | None = 42):
    """Measure both runs with time.perf_counter(); verifies the results are identical."""
    data = generate_shipments(n, seed)
    t0 = time.perf_counter(); seq, seq_check = process_sequential(data, work_factor); t_seq = time.perf_counter() - t0
    t0 = time.perf_counter(); par, par_check = process_parallel(data, workers, work_factor); t_par = time.perf_counter() - t0
    return dict(n=n, workers=workers, work_factor=work_factor, sequential_s=t_seq, parallel_s=t_par,
                speedup=t_seq / t_par if t_par > 0 else float("inf"),
                identical=(seq == par and seq_check == par_check), lanes=len(seq))
