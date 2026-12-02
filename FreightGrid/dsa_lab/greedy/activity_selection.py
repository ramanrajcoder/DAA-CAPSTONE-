"""Activity (interval) selection: greedy by earliest finish time. Optimal."""
from __future__ import annotations
from shared.algorithms import merge_sort as sorted_manual


def activity_selection(activities):
    """activities: list of (start, finish) pairs. Returns indices (into the input) of a maximum-size set of
    mutually compatible activities, in time order. Activities touching at an endpoint are compatible."""
    for i, (s, f) in enumerate(activities):
        if f < s:
            raise ValueError(f"activity {i} finishes before it starts: {(s, f)}")
    order = sorted_manual(range(len(activities)), key=lambda i: (activities[i][1], activities[i][0]))
    chosen, last_finish = [], None
    for i in order:
        s, f = activities[i]
        if last_finish is None or s >= last_finish:
            chosen.append(i)
            last_finish = f
    return chosen


def is_compatible_set(activities, chosen) -> bool:
    iv = sorted_manual(activities[i] for i in chosen)
    return all(iv[k][1] <= iv[k + 1][0] for k in range(len(iv) - 1))


def max_activities_bruteforce(activities) -> int:
    """Exponential reference answer (n <= 18) used by tests."""
    n = len(activities)
    if n > 18:
        raise ValueError("brute force limited to n <= 18")
    best = 0
    for mask in range(1 << n):
        idx = [i for i in range(n) if mask >> i & 1]
        if len(idx) > best and is_compatible_set(activities, idx):
            best = len(idx)
    return best
