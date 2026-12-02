"""Monte Carlo vs Las Vegas demonstrations."""
from __future__ import annotations
import random


# ---- Task: find the index of a 1 in an array in which half the entries are 1 --------------------
def las_vegas_find_one(arr, rng: random.Random):
    """Always correct; the NUMBER of probes is random (geometric, expected 2 when half are 1s)."""
    if not any(arr):
        raise ValueError("array contains no 1")
    probes = 0
    while True:
        probes += 1
        i = rng.randrange(len(arr))
        if arr[i] == 1:
            return i, probes


def monte_carlo_find_one(arr, k: int, rng: random.Random):
    """Fixed running time (k probes); may FAIL (return None) with probability (1/2)^k."""
    for _ in range(k):
        i = rng.randrange(len(arr))
        if arr[i] == 1:
            return i
    return None


def compare_monte_carlo_las_vegas(n: int = 1000, trials: int = 2000, k: int = 3, seed: int | None = None):
    rng = random.Random(seed)
    arr = [i % 2 for i in range(n)]
    rng.shuffle(arr)
    lv_probes = [las_vegas_find_one(arr, rng)[1] for _ in range(trials)]
    mc_fail = sum(1 for _ in range(trials) if monte_carlo_find_one(arr, k, rng) is None)
    return dict(
        las_vegas_mean_probes=sum(lv_probes) / trials, las_vegas_max_probes=max(lv_probes),
        las_vegas_error_rate=0.0, las_vegas_probe_samples=lv_probes,
        monte_carlo_probes=k, monte_carlo_error_rate=mc_fail / trials,
        monte_carlo_theoretical_error=0.5 ** k, las_vegas_theoretical_expected_probes=2.0,
    )


# ---- Classic Monte Carlo: Miller-Rabin primality ------------------------------------------------
def miller_rabin(n: int, rounds: int = 10, seed: int | None = None) -> bool:
    """Monte Carlo primality test. 'composite' answers are always right; 'prime' may be wrong with
    probability <= 4^-rounds."""
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29):
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    rng = random.Random(seed)
    for _ in range(rounds):
        a = rng.randrange(2, n - 1)
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True
