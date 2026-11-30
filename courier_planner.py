"""
Mini-Courier Planner  --  DAA Capstone
======================================
Integrates four algorithm families from the lab assessments:

  1. Sorting              -> Merge Sort  (parcel prioritisation)      O(n log n)
  2. Dynamic Programming  -> 0/1 Knapsack (box filling)               O(n * W)
  3. Graph algorithms     -> Dijkstra with min-heap (shortest paths)  O((V+E) log V)
  4. Approximation        -> Nearest-Neighbour TSP heuristic          O(k^2)

Pipeline:  load parcels -> sort -> knapsack -> Dijkstra -> NN-TSP -> final route
"""
import csv
import heapq
import itertools
import random
import time
from dataclasses import dataclass

DEPOT = 0  # node id of the courier hub


# ----------------------------------------------------------------------------
# Data design
# ----------------------------------------------------------------------------
@dataclass
class Parcel:
    pid: int            # parcel id
    dest: int           # delivery node in the customer graph
    weight: int         # kg
    priority: int       # 1 (low) .. 10 (urgent)  -> "value" in knapsack
    deadline: int       # hours from dispatch

    def __repr__(self):
        return (f"P{self.pid}(dest={self.dest}, w={self.weight}kg, "
                f"pri={self.priority}, due={self.deadline}h)")


def load_parcels(path):
    with open(path, newline="") as f:
        return [Parcel(int(r["pid"]), int(r["dest"]), int(r["weight"]),
                       int(r["priority"]), int(r["deadline"]))
                for r in csv.DictReader(f)]


def load_graph(path):
    """Edge list CSV (u,v,dist) -> undirected adjacency list {u: [(v, w), ...]}."""
    g = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            u, v, w = int(r["u"]), int(r["v"]), float(r["dist"])
            g.setdefault(u, []).append((v, w))
            g.setdefault(v, []).append((u, w))
    return g


# ----------------------------------------------------------------------------
# Phase 2a: Sorting  (Merge Sort - stable, guaranteed O(n log n))
# ----------------------------------------------------------------------------
def sort_key(p):
    """Earliest deadline first; ties broken by higher priority."""
    return (p.deadline, -p.priority)


def merge_sort(arr, key=sort_key):
    if len(arr) <= 1:
        return arr[:]
    mid = len(arr) // 2
    left, right = merge_sort(arr[:mid], key), merge_sort(arr[mid:], key)
    out, i, j = [], 0, 0
    while i < len(left) and j < len(right):
        if key(left[i]) <= key(right[j]):     # <= keeps the sort stable
            out.append(left[i]); i += 1
        else:
            out.append(right[j]); j += 1
    out.extend(left[i:]); out.extend(right[j:])
    return out


def insertion_sort(arr, key=sort_key):          # baseline for comparison, O(n^2)
    a = arr[:]
    for i in range(1, len(a)):
        cur, j = a[i], i - 1
        while j >= 0 and key(a[j]) > key(cur):
            a[j + 1] = a[j]; j -= 1
        a[j + 1] = cur
    return a


def quick_sort(arr, key=sort_key):              # baseline, avg O(n log n)
    if len(arr) <= 1:
        return arr[:]
    pivot = key(arr[len(arr) // 2])
    return (quick_sort([x for x in arr if key(x) < pivot], key)
            + [x for x in arr if key(x) == pivot]
            + quick_sort([x for x in arr if key(x) > pivot], key))


# ----------------------------------------------------------------------------
# Phase 2b: Dynamic Programming - 0/1 Knapsack
# ----------------------------------------------------------------------------
def knapsack(parcels, capacity):
    """
    Choose the subset of parcels with max total priority s.t. total weight <= capacity.
    dp[i][w] = best priority using the first i parcels with capacity w.
    Returns (best_value, chosen_parcels, dp_table).
    """
    n = len(parcels)
    dp = [[0] * (capacity + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        p = parcels[i - 1]
        for w in range(capacity + 1):
            dp[i][w] = dp[i - 1][w]                                   # skip parcel
            if p.weight <= w:                                         # take parcel
                dp[i][w] = max(dp[i][w], dp[i - 1][w - p.weight] + p.priority)
    # backtrack to recover the chosen set
    chosen, w = [], capacity
    for i in range(n, 0, -1):
        if dp[i][w] != dp[i - 1][w]:
            chosen.append(parcels[i - 1]); w -= parcels[i - 1].weight
    chosen.reverse()
    return dp[n][capacity], chosen, dp


def knapsack_brute_force(parcels, capacity):    # used only to verify correctness
    best = 0
    for r in range(len(parcels) + 1):
        for combo in itertools.combinations(parcels, r):
            if sum(p.weight for p in combo) <= capacity:
                best = max(best, sum(p.priority for p in combo))
    return best


# ----------------------------------------------------------------------------
# Phase 3a: Dijkstra's shortest path (min-heap)
# ----------------------------------------------------------------------------
def dijkstra(graph, src):
    dist = {v: float("inf") for v in graph}
    prev = {v: None for v in graph}
    dist[src] = 0
    pq = [(0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue                           # stale heap entry
        for v, w in graph[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v], prev[v] = nd, u
                heapq.heappush(pq, (nd, v))
    return dist, prev


def build_path(prev, src, dst):
    path, cur = [], dst
    while cur is not None:
        path.append(cur); cur = prev[cur]
    path.reverse()
    return path if path and path[0] == src else []


def floyd_warshall(graph):                     # used only to verify Dijkstra
    nodes = list(graph)
    d = {u: {v: (0 if u == v else float("inf")) for v in nodes} for u in nodes}
    for u in graph:
        for v, w in graph[u]:
            d[u][v] = min(d[u][v], w)
    for k in nodes:
        for i in nodes:
            for j in nodes:
                if d[i][k] + d[k][j] < d[i][j]:
                    d[i][j] = d[i][k] + d[k][j]
    return d


# ----------------------------------------------------------------------------
# Phase 3b: Nearest-Neighbour TSP approximation
# ----------------------------------------------------------------------------
def nearest_neighbor_tsp(stops, depot, sp):
    """
    stops : set/list of nodes to visit      sp : sp[a][b] = shortest distance a->b
    Start at depot, always go to the closest unvisited stop, finally return to depot.
    Returns (order, total_length).
    """
    unvisited, order, cur, total = set(stops) - {depot}, [depot], depot, 0.0
    while unvisited:
        nxt = min(unvisited, key=lambda s: sp[cur][s])
        total += sp[cur][nxt]; order.append(nxt); unvisited.remove(nxt); cur = nxt
    total += sp[cur][depot]; order.append(depot)
    return order, total


def tsp_brute_force(stops, depot, sp):          # optimal tour, small k only
    stops = list(set(stops) - {depot})
    best = float("inf")
    for perm in itertools.permutations(stops):
        d, cur = 0.0, depot
        for s in perm:
            d += sp[cur][s]; cur = s
        best = min(best, d + sp[cur][depot])
    return best


# ----------------------------------------------------------------------------
# Integrated pipeline
# ----------------------------------------------------------------------------
def plan_delivery(parcels, graph, capacity, verbose=True):
    timings = {}

    t = time.perf_counter()
    sorted_parcels = merge_sort(parcels)
    timings["sort"] = time.perf_counter() - t

    t = time.perf_counter()
    value, chosen, dp = knapsack(sorted_parcels, capacity)
    timings["knapsack"] = time.perf_counter() - t

    stops = sorted({p.dest for p in chosen})
    t = time.perf_counter()
    sp, prevs = {}, {}
    for s in [DEPOT] + stops:                   # Dijkstra from depot + every stop
        sp[s], prevs[s] = dijkstra(graph, s)
    timings["dijkstra"] = time.perf_counter() - t

    t = time.perf_counter()
    order, length = nearest_neighbor_tsp(stops, DEPOT, sp)
    timings["tsp"] = time.perf_counter() - t

    # expand the stop order into the real road-level path
    full_path = [DEPOT]
    for a, b in zip(order, order[1:]):
        full_path += build_path(prevs[a], a, b)[1:]

    result = dict(sorted=sorted_parcels, value=value, chosen=chosen, dp=dp,
                  stops=stops, order=order, length=length, full_path=full_path,
                  timings=timings, sp=sp)
    if verbose:
        print_report(result, capacity)
    return result


def print_report(r, capacity):
    print("=" * 66)
    print("MINI-COURIER PLANNER - DELIVERY PLAN")
    print("=" * 66)
    print(f"\n[1] Parcels sorted by deadline (then priority) - first 8 of {len(r['sorted'])}:")
    for p in r["sorted"][:8]:
        print("   ", p)
    print(f"\n[2] Knapsack (capacity {capacity} kg): total priority = {r['value']}")
    tw = sum(p.weight for p in r["chosen"])
    print(f"    Selected {len(r['chosen'])} parcels, total weight {tw}/{capacity} kg:")
    for p in r["chosen"]:
        print("   ", p)
    print(f"\n[3] Delivery stops (customer nodes): {r['stops']}")
    print(f"    Nearest-neighbour route : {' -> '.join(map(str, r['order']))}")
    print(f"    Full road-level path    : {' -> '.join(map(str, r['full_path']))}")
    print(f"    Total route length      : {r['length']:.1f} km")
    print("\n[4] Runtime of each step:")
    for k, v in r["timings"].items():
        print(f"    {k:<10}: {v * 1000:9.4f} ms")


# ----------------------------------------------------------------------------
# Synthetic data generators (for scalability tests)
# ----------------------------------------------------------------------------
def random_parcels(n, num_nodes, seed=1):
    rnd = random.Random(seed)
    return [Parcel(i + 1, rnd.randint(1, num_nodes - 1), rnd.randint(1, 15),
                   rnd.randint(1, 10), rnd.randint(1, 48)) for i in range(n)]


def random_graph(num_nodes, extra_edges_per_node=3, seed=1):
    """Connected random weighted graph: random spanning chain + extra edges."""
    rnd = random.Random(seed)
    g = {i: [] for i in range(num_nodes)}
    def add(u, v, w):
        g[u].append((v, w)); g[v].append((u, w))
    for i in range(1, num_nodes):
        add(i, rnd.randint(0, i - 1), rnd.randint(1, 20))
    for _ in range(num_nodes * extra_edges_per_node):
        u, v = rnd.randrange(num_nodes), rnd.randrange(num_nodes)
        if u != v:
            add(u, v, rnd.randint(1, 20))
    return g


if __name__ == "__main__":
    import sys
    parcels = load_parcels("data/small_parcels.csv")
    graph = load_graph("data/small_graph.csv")
    cap = int(sys.argv[1]) if len(sys.argv) > 1 else 25
    plan_delivery(parcels, graph, cap)
