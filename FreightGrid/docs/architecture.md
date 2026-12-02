# Architecture

```
app.py                 single Streamlit entry point (sidebar, 21 sections)
integration/           ONLY package that imports all modules: workflow.py (steps 1-7), ui.py (navigation)
shared/                constants, schemas, validators, data_manager (central CSV-backed store), algorithms (merge sort, MinHeap), demo_data
freight_operations/    Module 1: sorting, searching, hashing, consolidation, knapsack, packing, service, ui
transport_network/     Module 2: graph, traversal, mst, shortest_paths, tsp, priority_queue, visualization, ui
dsa_lab/               Module 3: data_structures, randomized, backtracking, approximation, divide_conquer, greedy, parallel, analysis, engineering, benchmarks
```

Dependency rule (enforced by `tests/test_integration.py::test_modules_do_not_import_each_other`):
`shared` imports nothing from the other packages; each module imports only `shared`; only `integration` and `app.py` see every module.

Data flow: `DataManager` (singleton) owns companies, shipments, locations, roads, vehicles and the manifest.
Importing or editing a shipment bumps `DataManager.version` and clears any stale manifest; the hash index in
`FreightService` rebuilds when the version changes; `transport_network` reads the same locations/roads/manifest,
so a freight update is visible the next time routes are planned. Persistence is plain CSV in `data/`
(override with `FREIGHTGRID_DATA_DIR`); bundled samples are copied there on first run.
