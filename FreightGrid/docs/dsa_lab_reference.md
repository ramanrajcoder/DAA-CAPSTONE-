# Algorithm complexity reference

Notation: n = input size, L = key length, t = B-Tree minimum degree, V/E = vertices/edges, k = output size.
"Expected" = averaged over the algorithm's own random choices (not over inputs). "Amortized" = averaged over a worst-case sequence of operations.

## 1. Advanced data structures

| Structure | Insert | Search | Delete | Space | Notes |
|---|---|---|---|---|---|
| Trie | O(L) | O(L) | O(L) | O(N·L) worst | independent of number of keys; prefix queries O(L + k) |
| B-Tree (min degree t) | O(t·log_t n) | O(t·log_t n) | O(t·log_t n) | O(n) | height ≤ log_t((n+1)/2); built for block storage |
| B+ Tree | O(log n) | O(log n) | O(log n) | O(n) | range query O(log n + k) via leaf chain |
| Skip List | O(log n) expected | O(log n) expected | O(log n) expected | O(n) expected | ~2n pointers at p = ½; worst case O(n), vanishing probability |
| Splay Tree | O(log n) amortized | O(log n) amortized | O(log n) amortized | O(n) | one operation can take O(n); working-set property |
| Binomial Heap | O(log n) (O(1) amortized) | O(n) | O(log n) | O(n) | find-min O(log n), extract-min O(log n), merge O(log n), decrease-key O(log n) |
| Fibonacci Heap | O(1) | O(n) | O(log n) amortized | O(n) | find-min O(1), merge O(1), decrease-key O(1) amortized, extract-min O(log n) amortized |

## 2. Randomized algorithms

| Algorithm | Type | Expected time | Worst case | Success / correctness |
|---|---|---|---|---|
| Randomized QuickSort | Las Vegas | O(n log n) (≈ 2n ln n comparisons) | O(n²) | always correct |
| Randomized QuickSelect | Las Vegas | O(n) (≤ 4n comparisons) | O(n²) | always correct |
| Karger min-cut (1 trial) | Monte Carlo | O(E·α(V)) | same | finds a given min cut with probability ≥ 2/(n(n−1)) |
| Karger (⌈n²/2 · ln n⌉ trials) | Monte Carlo | O(n²·E·log n) | same | failure probability ≤ 1/n |
| Miller-Rabin (r rounds) | Monte Carlo | O(r·log³ n) | same | "composite" always right; "prime" wrong with prob ≤ 4^−r |
| Universal hashing | randomized | O(1 + n/m) expected chain | O(n) | Pr[h(x)=h(y)] ≤ 1/m for any x ≠ y |

## 3. Backtracking and Branch & Bound

| Algorithm | Time | Notes |
|---|---|---|
| N-Queens (all solutions) | O(n!) upper bound; far fewer nodes in practice | bitmask pruning; 8 queens = 92 solutions |
| Hamiltonian cycle | O(n!) worst case; O(n²·2ⁿ) with Held-Karp-style DP | NP-complete |
| Branch & Bound TSP | O(n!) worst case, data-dependent in practice | bound = length so far + cheapest outgoing edge of each remaining city |

## 4. Approximation algorithms

| Problem | Algorithm | Time | Guarantee |
|---|---|---|---|
| Vertex Cover | maximal matching, take both endpoints | O(V + E) | ≤ 2·OPT |
| Set Cover | greedy (most new elements) | O(Σ\|S\|) with bucket / O(n·m) as coded | ≤ H(d) ≤ ln d + 1 times OPT |
| Metric TSP | MST preorder walk | O(n²) (Prim) | ≤ 2·OPT (needs triangle inequality) |
| TSP (heuristic) | nearest neighbour | O(n²) | no constant guarantee |
| TSP exact | brute force | O(n!) | optimal; infeasible beyond n ≈ 12 |

Why exact is expensive: (n−1)! tours. At 10⁹ tours/s, n = 20 needs ≈ 3.9 years, n = 25 ≈ 2·10⁷ years.

## 5. Divide and conquer

| Algorithm | Recurrence | Time |
|---|---|---|
| Closest pair | T(n) = 2T(n/2) + O(n) | O(n log n) (brute force O(n²)) |
| QuickHull | T(n) = T(a) + T(b) + O(n), a + b ≤ n | expected O(n log n), worst O(n²) |
| Binary search | T(n) = T(n/2) + O(1) | O(log n) |

## 6. Greedy algorithms

| Algorithm | Time | Optimal? |
|---|---|---|
| Huffman coding | O(n + σ log σ) (σ distinct symbols) | yes: minimum expected code length among prefix codes |
| Activity selection | O(n log n) (sort), O(n) if pre-sorted | yes (exchange argument) |

## 7. Parallel processing

| Concept | Formula / note |
|---|---|
| Amdahl's law | S(n) = 1 / ((1 − p) + p/n); limit 1/(1 − p) |
| Gustafson's law | S(n) = (1 − p) + p·n |
| MapReduce word count | map O(N/w) per worker, shuffle O(distinct keys), reduce O(N) total; combiner cuts shuffle volume |
| Practical speedup | T_par ≈ serial + parallel/w + overhead (start-up, pickling, merge). Small workloads often run *slower* in parallel. |

## 8. Analysis topics

| Topic | Summary |
|---|---|
| Master theorem | T(n) = aT(n/b) + Θ(nᶜ logᵏ n): c < log_b a → Θ(n^{log_b a}); c = log_b a → Θ(nᶜ log^{k+1} n); c > log_b a → Θ(nᶜ logᵏ n) |
| Dynamic array (doubling) | n appends perform < 3n element writes; amortized < 3 per append. Accounting: 3 credits per append. Potential: Φ = 2·size − capacity gives amortized work exactly 3. |
| Constant-increment growth | Θ(n²) total, Θ(n) amortized |
| Cache-aware | blocking / tiling with a tuned block size; O(n²/B) misses for transpose in the ideal-cache model |
| Cache-oblivious | recursive halving (transpose, matrix multiply, van Emde Boas layout) reaches the same bounds without knowing B or M |
| Complexity classes | P ⊆ NP; NP-complete = NP ∩ NP-hard. Graph k-colouring (k ≥ 3) and decision-TSP are NP-complete; optimisation TSP is NP-hard. P vs NP is open. |

## 9. Theory versus measurement

Big-O is an asymptotic statement about abstract operations. A stopwatch measures one implementation on one machine and input range, including constants, interpreter overhead, cache behaviour, memory allocation, garbage collection, process start-up and noise. Therefore:

* a Θ(n log n) algorithm can look linear (log-log slope ≈ 1.1) over a narrow range;
* a C-implemented Θ(n log n) routine (`sorted`, `heapq`) can beat a pure-Python Θ(n) routine at practical sizes;
* the dashboard reports a measured log-log slope and a least-squares best-fit model, and says when too few points make a fit ambiguous. Exponential algorithms are capped (n ≤ 9–14) so the UI stays responsive.
