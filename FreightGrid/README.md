# FreightGrid — Multiple Networks. One Optimized Delivery System.

An academic Data Structures & Algorithms project that merges three modules into one Streamlit application:
**Freight Operations** (shipments, sorting, searching, consolidation, Knapsack vehicle selection),
**Transport Network** (graphs, shortest paths, MST, TSP route planning) and the **DSA Laboratory**
(advanced structures and algorithm demos). All demo data is synthetic. There is no pricing, cost, revenue,
payment or any financial logic anywhere; distances are kilometres.

## 1. Quick start
```bash
pip install -r requirements.txt
streamlit run app.py
```
Run the tests: `python -m pytest tests`

## 2. Module status (read this)
* `freight_operations` — supplied Module 1, refactored onto the shared layer.
* `transport_network` — **Module 2 was not supplied; it was written from the specification.** See `docs/integration_notes.md`.
* `dsa_lab` — supplied Module 3, extended (engineering package, single-section API, built-in sort/heap removed from cores).

## 3. Features
Dashboard; company, shipment and upload management with validation and duplicate rejection; sorting and searching labs;
route-corridor consolidation; two-constraint Knapsack vehicle selection; consolidated manifest (CSV/JSON download);
road-network visualisation, connectivity, MST, shortest paths; delivery route planning; end-to-end workflow page;
advanced DSA demos, benchmarks, profiling and refactoring case study.

## 4. Folder structure
```
app.py  requirements.txt  README.md  pytest.ini  .gitignore
shared/  integration/  freight_operations/  transport_network/  dsa_lab/  tests/  docs/
```
Details in `docs/architecture.md`.

## 5. Unified data schema
Shipments (12 fixed fields), companies, locations (city_id, city_name, state, hub_type), roads
(source, destination, distance, is_bidirectional, route_status), vehicles (6 fields). Sample CSVs live in
`freight_operations/data` and `transport_network/data`; working copies are written to `data/`
(override with `FREIGHTGRID_DATA_DIR`). Use the Shipment Management page to reset to the samples.

## 6. Workflow
Import → processing (merge sort by priority) → consolidation → Knapsack vehicle selection → network matching and
connectivity → route planning (Nearest Neighbour, 2-opt, exact Held-Karp when small) → final output.
Run it in sidebar section **13. Delivery Workflow**.

## 7. Sections
1 Dashboard · 2–9 Freight Operations · 10–12 Transport Network · 13 Workflow · 14–21 DSA Laboratory groups
(data structures, randomized, backtracking/B&B, approximation, D&C/greedy/Huffman, parallel/MapReduce,
complexity/amortized/cache, engineering/theory/benchmarks).

## 8. Algorithms
Full syllabus matrix with file, UI section, test, time and space: `docs/algorithms.md`. Complexity table: `docs/complexity_analysis.md`.
All algorithm cores are hand-written (a test fails if `sorted`, `.sort` or `heapq` appear in them).

## 9. Testing
`python -m pytest tests` covers each module, cross-module integration, all 21 UI sections via Streamlit's headless AppTest,
module-independence, and a no-financial-logic scan. One test is skipped by design (Counting Sort's huge-range guard).

## 10. Benchmarks
Benchmark pages time real executions on your machine; nothing is hard-coded.

## 11. Dependencies
streamlit, pandas, numpy, plotly, matplotlib, pytest (see `requirements.txt`). Python 3.10+.

## 12. Academic rules followed
No finance logic; algorithmic trading appears only as theory text; synthetic data is labelled; errors are not swallowed by broad `except`.

## 13. Known limitations
Consolidation is a greedy heuristic; routes are depot-return tours without pickup/delivery ordering; exact TSP only for small
instances; the 21-section list was defined from the built modules (original list unavailable). See `docs/integration_notes.md`.

## 14. Troubleshooting
Port busy: `streamlit run app.py --server.port 8502`. Stale data: reset to sample data in Shipment Management or delete `data/`.

## 15. Documentation
`docs/architecture.md`, `docs/algorithms.md`, `docs/complexity_analysis.md`, `docs/integration_notes.md`, `docs/dsa_lab_reference.md`.
