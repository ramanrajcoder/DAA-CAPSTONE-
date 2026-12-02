# Complexity Analysis

| Component | Operation | Time | Space | Notes |
|---|---|---|---|---|
| Shipment hash index | build / lookup | O(n) / O(1) expected | O(n) | chaining, universal hash, p = 2^61 − 1 |
| Priority ordering (merge sort) | n shipments | O(n log n) | O(n) | stable |
| Route grouping | pairwise longest common sub-path | O(n² · L²) | O(L) | L = route length (≤ 5 here) |
| Vehicle selection | two-constraint Knapsack | O(n · Wc · Vc) | O(n · Wc · Vc) | Wc, Vc = discretised capacities (numpy grid) |
| Network build | roads → adjacency lists | O(V + E) | O(V + E) | |
| Shortest path (single source) | Dijkstra with own binary heap | O((V + E) log V) | O(V) | |
| All-pairs distances | Floyd-Warshall | O(V³) | O(V²) | V = 12 cities |
| Route planning | Nearest Neighbour / 2-opt | O(k²) / O(k²) per pass | O(k) | k = stops |
| Route planning (exact) | Held-Karp | O(k² 2^k) | O(k 2^k) | used only for small k (≤ `exact_limit`) |
| Whole workflow | steps 1-7 | dominated by consolidation O(n²L²) + Knapsack | | |

All benchmark numbers shown in the application come from real runs on the machine executing the app; none are hard-coded.
