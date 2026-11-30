# Mini-Courier Planner (DAA Capstone – ETCCDA302)

An integrated Python prototype that takes parcels and a road network and produces
(1) a prioritised parcel list, (2) an optimal load for one trip, and (3) an ordered delivery route.

## How to run
```
pip install matplotlib            # only needed for charts
python courier_planner.py [capacity_kg]     # demo on data/small_*.csv  (default 25 kg)
python test_and_benchmark.py                # correctness tests + runtime charts
```
Outputs are written to `outputs/` (charts, run traces).

## Phase 1 – Design
**Problem.** A courier hub (node 0) holds many parcels. One van trip has a weight limit.
Choose which parcels to carry, then plan the order of customer visits.

**Data design**
| Item | Format |
|---|---|
| Parcel | `pid, dest (graph node), weight (kg), priority (1-10), deadline (hours)` – `data/small_parcels.csv` |
| Graph | Undirected weighted edge list `u, v, dist (km)` → adjacency list `{u: [(v, w)]}` – `data/small_graph.csv` |

**Pipeline**
```
parcels.csv ──► Merge Sort (deadline, then priority) ──► 0/1 Knapsack DP (max priority within capacity)
                                                              │ chosen parcels → set of destination nodes
graph.csv ──► Dijkstra from depot + each stop ──► shortest-distance matrix
                                                              ▼
                              Nearest-Neighbour TSP over stops (depot → … → depot)
                                                              ▼
                              Expand to road-level path using Dijkstra predecessors
```
**Why these techniques**
| Task | Algorithm | Complexity | Reason |
|---|---|---|---|
| Prioritise | Merge Sort | O(n log n) time, O(n) space | Stable (keeps priority tie-break), no O(n²) worst case |
| Box filling | 0/1 Knapsack DP | O(nW) time/space | A parcel is taken whole or not at all; greedy is not optimal |
| Shortest paths | Dijkstra + min-heap | O((V+E) log V) | Non-negative road distances |
| Route order | Nearest-Neighbour TSP | O(k²) | TSP is NP-hard; heuristic is fast and gives usable tours |

## Phase 2 – Sorting and Knapsack (sample run, capacity 25 kg)
Sorted by deadline: P3(4h), P8(5h), P1(6h), P5(8h), P6(10h), P2(12h), P10(12h), P7(18h) …
Knapsack picks **P3, P8, P1, P10, P7** → total priority **37**, weight **23/25 kg**.
(`knapsack()` also returns the full DP table; backtracking over it recovers the chosen set.)

## Phase 3 – Graph and Route (sample run)
Stops: 3, 5, 6, 7, 8. Route: `0 → 8 → 7 → 6 → 5 → 3 → 0`
Road-level path: `0 → 8 → 9 → 7 → 6 → 5 → 4 → 3 → 1 → 2 → 0`, **total 29.0 km**.
Full trace: `outputs/sample_run_output.txt`.

## Phase 4 – Testing and Performance
Correctness (`outputs/test_and_benchmark_output.txt`):
* Merge/Quick/Insertion sort equal Python's `sorted()`.
* Knapsack equals brute force on 30 random instances; weight limit respected.
* Dijkstra equals Floyd–Warshall on 5 random graphs.
* NN tour is never shorter than the optimal tour; on 20 random 7-stop cases it was on average
  **5.9 %** longer than optimal (worst case **16.5 %**).

Full-pipeline runtime (ms, one run each):
| parcels | nodes | cap | sort | knapsack | dijkstra | tsp | route km |
|---|---|---|---|---|---|---|---|
| 10 | 10 | 25 | 0.017 | 0.073 | 0.033 | 0.005 | 40.0 |
| 50 | 100 | 60 | 0.071 | 0.382 | 1.580 | 0.024 | 158.0 |
| 200 | 500 | 100 | 0.364 | 2.636 | 23.785 | 0.183 | 476.0 |
| 500 | 1000 | 150 | 0.956 | 11.139 | 103.977 | 0.492 | 1038.0 |
| 1000 | 2000 | 200 | 2.364 | 33.169 | 418.864 | 1.577 | 1573.0 |

Charts: `outputs/runtime_charts.png` (each algorithm vs input size), `outputs/pipeline_breakdown.png`.

**Observations**
* Insertion sort grows quadratically (≈107 ms at n=1600) while merge/quick stay at a few ms; Python's built-in Timsort is fastest because it is C-implemented.
* Knapsack grows linearly in n for fixed W (O(nW)).
* Dijkstra dominates the pipeline for large graphs because it is run once per stop (k+1 runs).
* NN-TSP is cheap but not optimal.

**Possible optimisations**
1. Stop Dijkstra early once all stops are settled, or run it only from stops (graph is undirected, so distances are symmetric).
2. Use a 1-D knapsack array (O(W) space) when the full DP table isn't needed.
3. Improve the NN tour with 2-opt local search.
4. Use multiple trips: repeat knapsack on leftover parcels.
5. Add time-window checks so deadlines are enforced along the route, not only in sorting.

## Phase 5 – Limitations
* Deadlines affect order and parcel pool, but route arrival times are not checked against them.
* Knapsack uses priority as value; a different weighting (e.g. penalty for late delivery) could be used.
* Run times are single-machine measurements and vary slightly between runs.
