# Algorithms and Syllabus Coverage

Every row below points at real code and a real test file in this repository. "Test" names the file that
exercises it; the full-suite result is quoted in the README (nothing is claimed that was not executed).
Time / space are worst case unless stated. n = items, V/E = vertices/edges, W = capacity.

| Topic | Implemented | Code | UI section | Test | Time | Space |
|---|---|---|---|---|---|---|
| Math foundations: recurrences, Master theorem, substitution check | Yes | `dsa_lab/analysis/master_theorem.py` | 20 | `test_analysis.py` | O(1) per solve | O(1) |
| Asymptotics: growth tables, Big-O/Ω/Θ witness checks | Yes | `dsa_lab/analysis/growth.py` | 20 | `test_analysis.py` | O(n_max) check | O(1) |
| Merge sort | Yes | `freight_operations/sorting.py`, `shared/algorithms.py` | 5 | `test_sorting.py` | O(n log n) | O(n) |
| Quick sort (randomised pivot) | Yes | `freight_operations/sorting.py`, `dsa_lab/randomized/quicksort.py` | 5, 15 | `test_sorting.py`, `test_randomized.py` | O(n log n) exp., O(n²) worst | O(log n) |
| Heap sort | Yes | `freight_operations/sorting.py` | 5 | `test_sorting.py` | O(n log n) | O(1) |
| Counting / Radix sort | Yes | `freight_operations/sorting.py` | 5 | `test_sorting.py` | O(n + k) / O(d(n + b)) | O(n + k) |
| Linear / Binary / Interpolation search | Yes | `freight_operations/searching.py` | 6 | `test_searching.py` | O(n) / O(log n) / O(log log n) avg | O(1) |
| Hashing (chaining, universal family) | Yes | `freight_operations/hashing.py`, `dsa_lab/randomized/universal_hashing.py` | 6, 15 | `test_searching.py`, `test_randomized.py` | O(1) expected | O(n) |
| Amortized analysis (aggregate, accounting, potential) | Yes | `dsa_lab/analysis/amortized.py` | 20 | `test_analysis.py` | O(1) amortised append | O(n) |
| Randomised algorithms: quicksort, Karger min-cut, Monte Carlo / Las Vegas | Yes | `dsa_lab/randomized/` | 15 | `test_randomized.py` | see file docstrings | — |
| Cache-aware / oblivious (LRU simulator, blocked and recursive transpose) | Yes | `dsa_lab/analysis/cache.py` | 20 | `test_analysis.py` | O(n²) | O(n²) |
| Real-world use cases | Theory text only (by design) | `dsa_lab/ui.py` (`USE_CASES`) | 21 | `test_ui_smoke.py` | — | — |
| Divide & conquer: binary search, closest pair, convex hull | Yes | `dsa_lab/divide_conquer/` | 18 | `test_divide_greedy.py` | O(log n) / O(n log n) | O(n) |
| Greedy: activity selection, Huffman | Yes | `dsa_lab/greedy/` | 18 | `test_divide_greedy.py` | O(n log n) | O(n) |
| Dynamic programming: 0/1 Knapsack (tabulation, memoisation, two-constraint), matrix-chain, LCS | Yes | `freight_operations/knapsack.py`, `dynamic_programming.py` | 8 | `test_dynamic_programming.py`, `test_grouping_and_packing.py` | O(nW) / O(n³) / O(nm) | O(nW) / O(n²) / O(nm) |
| Graphs: BFS, DFS, connected + strongly connected components (Kosaraju) | Yes | `transport_network/traversal.py` | 10 | `test_transport_network.py` | O(V + E) | O(V) |
| Shortest paths: Dijkstra, Bellman-Ford, Floyd-Warshall | Yes | `transport_network/shortest_paths.py` | 11 | `test_transport_network.py` | O((V+E) log V) / O(VE) / O(V³) | O(V) / O(V) / O(V²) |
| Minimum spanning tree: Kruskal (union-find), Prim (own heap) | Yes | `transport_network/mst.py` | 10 | `test_transport_network.py` | O(E log E) / O(E log V) | O(V + E) |
| Routing / TSP: nearest neighbour, 2-opt, Held-Karp (n ≤ 13), brute force (n ≤ 9) | Yes | `transport_network/tsp.py` | 12 | `test_transport_network.py` | O(n²) / O(n²) per pass / O(n²2ⁿ) / O(n!) | O(n) / O(n) / O(n2ⁿ) / O(n) |
| Advanced data structures: B-tree, B+ tree, skip list, splay tree, trie | Yes | `dsa_lab/data_structures/` | 14 | `test_data_structures.py` | O(log n) (trie O(len)) | O(n) |
| Heaps: binary (own `MinHeap`), binomial, Fibonacci | Yes | `shared/algorithms.py`, `transport_network/priority_queue.py`, `dsa_lab/data_structures/` | 14 | `test_data_structures.py`, `test_transport_network.py` | O(log n) push/pop | O(n) |
| Complexity classes: P/NP, certificates, graph colouring, TSP verification | Yes | `dsa_lab/analysis/complexity_classes.py` | 20 | `test_analysis.py` | exponential search, polynomial verify | O(n) |
| Backtracking: N-Queens, Hamiltonian cycle; Branch & Bound | Yes | `dsa_lab/backtracking/` | 16 | `test_backtracking_approx.py` | exponential | O(n) |
| Approximation: vertex cover, set cover, TSP 2-approximation | Yes | `dsa_lab/approximation/` | 17 | `test_backtracking_approx.py` | polynomial | O(n²) |
| Parallel processing and MapReduce (process pool) | Yes | `dsa_lab/parallel/` | 19 | `test_parallel_mapreduce.py` | O(n / p + overhead) | O(n) |
| Algorithm engineering: profiling (time, tracemalloc, cProfile) | Yes | `dsa_lab/engineering/profiling.py` | 21 | `test_engineering.py` | — | — |
| Technical-debt refactoring (O(n²) → O(n) case study) | Yes | `dsa_lab/engineering/refactoring.py` | 21 | `test_engineering.py` | O(n²) → O(n) | O(1) → O(n) |
| Competitive-programming heuristics (prefix sums, sparse table, two pointers, Kadane, binary search on answer, bitmasks) | Yes | `dsa_lab/engineering/heuristics.py` | 21 | `test_engineering.py` | see catalogue in the UI | — |
| Benchmarks (real measured runs, growth fit) | Yes | `dsa_lab/benchmarks/`, `transport_network/benchmarks.py` | 21, 11 | `test_benchmarks.py`, `test_transport_network.py` | — | — |

## Algorithms not implemented (pending / out of scope)
* **Algorithmic trading** – documented as theory only (section 21); no trading, pricing or financial code exists by design.
* **Module 2 as originally authored** – not supplied, so `transport_network` was written to the specification (see `integration_notes.md`).
* Exact TSP is deliberately restricted to small instances; large instances use Nearest Neighbour + 2-opt (heuristic, no optimality guarantee).

## Knapsack note
The 1-D Knapsack (weight only) is kept as an educational comparison. Vehicle selection uses the two-constraint
version (weight and volume) with priority score as value. Weights are rounded up and capacity down so a selected
set never exceeds a real limit; this makes the result safe but occasionally slightly conservative.
