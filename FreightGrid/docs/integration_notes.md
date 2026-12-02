# Integration Notes

## Honest status of the three modules
* **freight_operations (Module 1)** – supplied (earlier build). Refactored onto `shared/`: schema, validation and storage moved to the shared layer, grouping renamed `consolidation`, Knapsack split into `knapsack.py`. Public contract functions kept.
* **transport_network (Module 2)** – **NOT supplied.** It was written from the integration specification (graph, BFS/DFS, SCC, Kruskal/Prim, Dijkstra/Bellman-Ford/Floyd-Warshall, Nearest Neighbour/2-opt/Held-Karp, visualisation). If your original Module 2 exists, replace the package; it must offer `network_graph`, `plan_multi_stop_route` and `render_transport_network(page)` or the thin wrappers in `integration/` need adapting.
* **dsa_lab (Module 3)** – supplied; 221 tests passed at baseline. Changes: built-in `sorted`/`heapq` removed from algorithm cores (replaced by `shared/algorithms.py`), `render_dsa_lab_section` added, new `engineering/` package and two new sections.

## Unified schema
Shipments keep the 12 frozen fields. Companies, locations, roads and vehicles follow the integration prompt. Cities are identified by `city_name`. `shared.schemas.to_dsa_lab_records` adapts shipments to the flat format DSA Lab demos use.

## The 21 sections
The original prompt's 21-section list could not be recovered when this session was resumed, so the sections were defined from what was built: dashboard, 8 freight pages, 3 network pages, workflow, and 8 DSA Lab groups. Rename or regroup in `integration/ui.py` (`SECTIONS`) if your list differs.

## Demo data
Synthetic: 6 companies, 100 shipments, 12 cities, 21 roads, 8 vehicles. Every shipment route follows real open roads so route validation passes. No money values exist anywhere.

## Known limitations
* Consolidation is a greedy heuristic grouped by shared corridor; it is not globally optimal.
* Route planning treats each manifest as a depot-return tour over its destination cities; pickup/delivery ordering constraints are not modelled.
* The Parallel Processing demo can run on the live shipments (checkbox, via the `to_dsa_lab_records` adapter); the word-count MapReduce demo still uses text input.
