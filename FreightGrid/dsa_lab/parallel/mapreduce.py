"""A small but real MapReduce engine (map -> shuffle -> reduce) with optional multiprocessing."""
from __future__ import annotations
import re
from collections import Counter, defaultdict
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from typing import Callable, Iterable

_WORD = re.compile(r"[a-z0-9']+")


def make_pool(workers: int) -> ProcessPoolExecutor:
    """Process pool. Default start method is 'spawn': safe inside multithreaded hosts such as Streamlit
    (forking a multithreaded process can deadlock) and identical on Linux, macOS and Windows.
    Override with the environment variable DSA_LAB_MP_CONTEXT=fork|forkserver|spawn if your host cannot
    re-import its main script in worker processes."""
    method = os.environ.get("DSA_LAB_MP_CONTEXT", "spawn")
    return ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context(method))


def tokenize(text: str) -> list[str]:
    return _WORD.findall(text.lower())


# Mapper / reducer must be top-level functions so they can be pickled for worker processes.
def wordcount_mapper(line: str):
    for w in tokenize(line):
        yield w, 1


def sum_reducer(key, values):
    return sum(values)


def chunk_list(items, n_chunks: int):
    """Split into at most n_chunks contiguous, nearly equal chunks (never returns empty chunks)."""
    items = list(items)
    if not items:
        return []
    n_chunks = max(1, min(n_chunks, len(items)))
    size, extra = divmod(len(items), n_chunks)
    out, start = [], 0
    for i in range(n_chunks):
        end = start + size + (1 if i < extra else 0)
        out.append(items[start:end])
        start = end
    return out


def _map_chunk(args):
    chunk, mapper, combiner = args
    local = defaultdict(list)
    for rec in chunk:
        for k, v in mapper(rec):
            local[k].append(v)
    if combiner is not None:                       # local pre-aggregation shrinks the shuffle
        return {k: [combiner(k, vs)] for k, vs in local.items()}
    return dict(local)


def map_reduce(records: Iterable, mapper: Callable, reducer: Callable, *, workers: int = 1,
               combiner: Callable | None = None, return_stages: bool = False):
    """Run MapReduce. workers=1 -> sequential; workers>1 -> process pool for the map phase.

    mapper(record)    -> iterable of (key, value)
    reducer(key, [v]) -> value
    combiner          -> optional local reducer applied per chunk (must be associative & commutative)
    Returns {key: reduced_value} (plus stage dict if return_stages)."""
    chunks = chunk_list(records, max(workers, 1))
    payload = [(c, mapper, combiner) for c in chunks]
    if workers > 1 and len(chunks) > 1:
        with make_pool(workers) as ex:
            mapped = list(ex.map(_map_chunk, payload))
    else:
        mapped = [_map_chunk(p) for p in payload]
    shuffled = defaultdict(list)                    # shuffle: group values by key
    for part in mapped:
        for k, vs in part.items():
            shuffled[k].extend(vs)
    result = {k: reducer(k, vs) for k, vs in shuffled.items()}
    if return_stages:
        return result, dict(map_output=mapped, shuffle={k: list(v) for k, v in shuffled.items()}, reduce=result)
    return result


def word_count_mapreduce(lines, workers: int = 1, use_combiner: bool = True, return_stages=False):
    if isinstance(lines, str):
        lines = lines.splitlines()
    return map_reduce(lines, wordcount_mapper, sum_reducer, workers=workers,
                      combiner=sum_reducer if use_combiner else None, return_stages=return_stages)


def word_count_sequential(lines) -> dict[str, int]:
    """Plain Counter baseline used as ground truth."""
    if isinstance(lines, str):
        lines = lines.splitlines()
    c = Counter()
    for line in lines:
        c.update(tokenize(line))
    return dict(c)
