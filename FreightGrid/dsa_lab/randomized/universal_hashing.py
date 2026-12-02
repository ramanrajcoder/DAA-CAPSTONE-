"""Universal hashing (Carter-Wegman) and a chained hash table built on it."""
from __future__ import annotations
import random

MERSENNE_61 = (1 << 61) - 1


class UniversalHash:
    """h_{a,b}(x) = ((a*x + b) mod p) mod m with random a in [1,p-1], b in [0,p-1].

    For any two distinct keys, Pr[h(x) = h(y)] <= 1/m over the random choice of (a, b).
    """

    def __init__(self, m: int, p: int = MERSENNE_61, seed: int | None = None):
        if m < 1:
            raise ValueError("m must be >= 1")
        rng = random.Random(seed)
        self.m, self.p = m, p
        self.a, self.b = rng.randrange(1, p), rng.randrange(0, p)

    def __call__(self, key: int) -> int:
        return ((self.a * key + self.b) % self.p) % self.m


class UniversalHashTable:
    """Separate-chaining hash table; expected chain length is n/m for any key set."""

    def __init__(self, m: int = 16, seed: int | None = None):
        self.h = UniversalHash(m, seed=seed)
        self.buckets: list[list] = [[] for _ in range(m)]
        self._size = 0

    def __len__(self):
        return self._size

    def insert(self, key: int) -> bool:
        b = self.buckets[self.h(key)]
        if key in b:
            return False
        b.append(key)
        self._size += 1
        return True

    def search(self, key: int) -> bool:
        return key in self.buckets[self.h(key)]

    def delete(self, key: int) -> bool:
        b = self.buckets[self.h(key)]
        if key in b:
            b.remove(key)
            self._size -= 1
            return True
        return False

    def max_chain(self) -> int:
        return max((len(b) for b in self.buckets), default=0)


def collision_experiment(m: int = 64, n_keys: int = 64, trials: int = 300, seed: int | None = None):
    """Adversarial keys (all multiples of m) break the fixed hash x mod m, not universal hashing."""
    keys = [i * m for i in range(1, n_keys + 1)]
    fixed_max = max(sum(1 for k in keys if k % m == b) for b in range(m))
    rng = random.Random(seed)
    maxes = []
    for _ in range(trials):
        h = UniversalHash(m, seed=rng.randrange(1 << 30))
        counts = [0] * m
        for k in keys:
            counts[h(k)] += 1
        maxes.append(max(counts))
    return dict(fixed_hash_max_chain=fixed_max, universal_mean_max_chain=sum(maxes) / trials,
                universal_worst_max_chain=max(maxes), keys=n_keys, buckets=m, max_chain_samples=maxes)


def empirical_pair_collision_probability(x: int, y: int, m: int, trials: int = 20000, seed: int | None = None) -> float:
    if x == y:
        raise ValueError("keys must differ")
    rng = random.Random(seed)
    hits = 0
    for _ in range(trials):
        h = UniversalHash(m, seed=rng.randrange(1 << 40))
        hits += h(x) == h(y)
    return hits / trials
