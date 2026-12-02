"""Hash table with separate chaining and a Universal Hashing family.

Universal hashing (Carter-Wegman): pick a prime ``p`` larger than every key
and random ``a`` in [1, p-1], ``b`` in [0, p-1]; then

    h_{a,b}(k) = ((a * k + b) mod p) mod m

For any two distinct keys the collision probability is at most 1/m over the
random choice of (a, b), so no fixed input set can force bad behaviour.
"""

from __future__ import annotations

import random
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

MERSENNE_PRIME = (1 << 61) - 1  # 2^61 - 1 is prime


def key_to_int(key: Any) -> int:
    """Turn an int or str key into a non-negative integer."""
    if isinstance(key, bool):
        return int(key)
    if isinstance(key, int):
        return abs(key)
    return int.from_bytes(str(key).encode("utf-8"), "big")


class DivisionHash:
    """Naive hash h(k) = k mod m (weak for patterned keys)."""

    def __init__(self, bucket_count: int) -> None:
        self.bucket_count = bucket_count

    def __call__(self, key: Any) -> int:
        return key_to_int(key) % self.bucket_count


class UniversalHash:
    """One member h_{a,b} of the universal family."""

    def __init__(self, a: int, b: int, bucket_count: int, prime: int = MERSENNE_PRIME) -> None:
        if not 1 <= a < prime or not 0 <= b < prime:
            raise ValueError("need 1 <= a < p and 0 <= b < p")
        self.a, self.b, self.prime, self.bucket_count = a, b, prime, bucket_count

    def __call__(self, key: Any) -> int:
        return ((self.a * (key_to_int(key) % self.prime) + self.b) % self.prime) % self.bucket_count

    def __repr__(self) -> str:
        return f"UniversalHash(a={self.a}, b={self.b}, m={self.bucket_count})"


def draw_universal_hash(bucket_count: int, rng: Optional[random.Random] = None) -> UniversalHash:
    """Randomly pick a function from the universal family."""
    generator = rng or random.Random()
    return UniversalHash(
        generator.randrange(1, MERSENNE_PRIME),
        generator.randrange(0, MERSENNE_PRIME),
        bucket_count,
    )


class HashTable:
    """Separate-chaining hash map. Average O(1) put / get / delete.

    Worst case O(n) when every key lands in one chain. Space O(n + m).
    """

    def __init__(
        self,
        bucket_count: int = 64,
        hash_function: Optional[Callable[[Any], int]] = None,
        seed: Optional[int] = None,
    ) -> None:
        if bucket_count < 1:
            raise ValueError("bucket_count must be at least 1")
        self.bucket_count = bucket_count
        self.hash_function = hash_function or draw_universal_hash(bucket_count, random.Random(seed))
        self._buckets: List[List[Tuple[Any, Any]]] = [[] for _ in range(bucket_count)]
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def put(self, key: Any, value: Any) -> None:
        chain = self._buckets[self.hash_function(key)]
        for position, (existing, _) in enumerate(chain):
            if existing == key:
                chain[position] = (key, value)
                return
        chain.append((key, value))
        self._size += 1

    def get(self, key: Any, default: Any = None) -> Any:
        for existing, value in self._buckets[self.hash_function(key)]:
            if existing == key:
                return value
        return default

    def contains(self, key: Any) -> bool:
        sentinel = object()
        return self.get(key, sentinel) is not sentinel

    def delete(self, key: Any) -> bool:
        chain = self._buckets[self.hash_function(key)]
        for position, (existing, _) in enumerate(chain):
            if existing == key:
                del chain[position]
                self._size -= 1
                return True
        return False

    def chain_lengths(self) -> List[int]:
        return [len(chain) for chain in self._buckets]

    def stats(self) -> Dict[str, Any]:
        lengths = self.chain_lengths()
        colliding_pairs = sum(length * (length - 1) // 2 for length in lengths)
        return {
            "keys": self._size,
            "buckets": self.bucket_count,
            "load_factor": round(self._size / self.bucket_count, 3),
            "longest_chain": max(lengths) if lengths else 0,
            "empty_buckets": sum(1 for length in lengths if length == 0),
            "colliding_pairs": colliding_pairs,
        }


def build_index(records: Iterable[Any], key_function: Callable[[Any], Any], bucket_count: Optional[int] = None,
                seed: Optional[int] = 7) -> HashTable:
    """Index records by ``key_function``; each value is a list (duplicates kept)."""
    records = list(records)
    table = HashTable(bucket_count or max(64, 2 * len(records) + 1), seed=seed)
    for record in records:
        key = key_function(record)
        bucket = table.get(key)
        if bucket is None:
            table.put(key, [record])
        else:
            bucket.append(record)
    return table


def universal_hashing_demo(
    num_keys: int = 200,
    bucket_count: int = 101,
    trials: int = 50,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Compare a naive division hash against random universal hashes.

    The key set is adversarial for the naive hash: all keys are multiples of
    the table size, so ``k mod m`` is always 0 and every key collides. The
    universal family spreads the same keys because (a, b) are random.
    Everything is computed live; nothing is pre-recorded.
    """
    keys = [index * bucket_count for index in range(1, num_keys + 1)]

    def measure(hash_function: Callable[[Any], int]) -> Dict[str, int]:
        table = HashTable(bucket_count, hash_function)
        for key in keys:
            table.put(key, True)
        info = table.stats()
        return {"longest_chain": info["longest_chain"], "colliding_pairs": info["colliding_pairs"]}

    naive = measure(DivisionHash(bucket_count))
    rng = random.Random(seed)
    universal_runs = [measure(draw_universal_hash(bucket_count, rng)) for _ in range(trials)]
    pair_counts = [run["colliding_pairs"] for run in universal_runs]
    chains = [run["longest_chain"] for run in universal_runs]
    total_pairs = num_keys * (num_keys - 1) // 2
    return {
        "keys": num_keys,
        "buckets": bucket_count,
        "trials": trials,
        "naive_longest_chain": naive["longest_chain"],
        "naive_colliding_pairs": naive["colliding_pairs"],
        "universal_mean_colliding_pairs": round(sum(pair_counts) / trials, 2),
        "universal_min_colliding_pairs": min(pair_counts),
        "universal_max_colliding_pairs": max(pair_counts),
        "universal_mean_longest_chain": round(sum(chains) / trials, 2),
        "universal_max_longest_chain": max(chains),
        "expected_colliding_pairs_bound": round(total_pairs / bucket_count, 2),
    }
