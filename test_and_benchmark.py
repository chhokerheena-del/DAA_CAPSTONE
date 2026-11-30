"""Phase 4: correctness tests + runtime benchmarks (saves charts to outputs/)."""
import random, time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from courier_planner import *

def timeit(fn, *a, repeat=3):
    best = float("inf")
    for _ in range(repeat):
        t = time.perf_counter(); fn(*a); best = min(best, time.perf_counter() - t)
    return best

# ------------------------------------------------------------ correctness
def run_tests():
    print("CORRECTNESS TESTS"); print("-" * 50)
    # 1. sorting vs Python's built-in stable sort
    for n in (0, 1, 10, 200):
        ps = random_parcels(n, 20, seed=n)
        assert merge_sort(ps) == sorted(ps, key=sort_key)
        assert [sort_key(x) for x in quick_sort(ps)] == [sort_key(x) for x in sorted(ps, key=sort_key)]
        assert insertion_sort(ps) == sorted(ps, key=sort_key)
    print("PASS  merge/quick/insertion sort match sorted()")

    # 2. knapsack vs brute force on 30 random instances
    for seed in range(30):
        ps = random_parcels(10, 20, seed=seed)
        cap = random.Random(seed).randint(10, 60)
        val, chosen, _ = knapsack(ps, cap)
        assert val == knapsack_brute_force(ps, cap)
        assert sum(p.weight for p in chosen) <= cap
        assert sum(p.priority for p in chosen) == val
    print("PASS  knapsack == brute force (30 random cases), weight limit respected")

    # 3. Dijkstra vs Floyd-Warshall
    for seed in range(5):
        g = random_graph(40, seed=seed); fw = floyd_warshall(g)
        for s in (0, 7, 23):
            d, _ = dijkstra(g, s)
            assert all(abs(d[v] - fw[s][v]) < 1e-9 for v in g)
    print("PASS  Dijkstra == Floyd-Warshall on 5 random graphs")

    # 4. NN-TSP vs optimal tour (approximation quality)
    ratios = []
    for seed in range(20):
        g = random_graph(30, seed=seed); sp = {u: dijkstra(g, u)[0] for u in g}
        stops = random.Random(seed).sample(range(1, 30), 7)
        _, nn = nearest_neighbor_tsp(stops, DEPOT, sp)
        opt = tsp_brute_force(stops, DEPOT, sp)
        assert nn >= opt - 1e-9
        ratios.append(nn / opt)
    print(f"PASS  NN tour >= optimal; ratio NN/OPT over 20 cases: "
          f"avg={sum(ratios)/len(ratios):.3f}, worst={max(ratios):.3f}")
    print()

# ------------------------------------------------------------ benchmarks
def benchmark():
    res = {}
    # sorting
    ns = [100, 200, 400, 800, 1600]
    res["sort"] = {"n": ns, "Merge": [], "Quick": [], "Insertion": [], "Built-in": []}
    for n in ns:
        ps = random_parcels(n, 50, seed=n)
        res["sort"]["Merge"].append(timeit(merge_sort, ps))
        res["sort"]["Quick"].append(timeit(quick_sort, ps))
        res["sort"]["Insertion"].append(timeit(insertion_sort, ps))
        res["sort"]["Built-in"].append(timeit(lambda: sorted(ps, key=sort_key)))
    # knapsack
    kn = [50, 100, 200, 400]
    res["knap"] = {"n": kn, "time": []}
    for n in kn:
        ps = random_parcels(n, 50, seed=n)
        res["knap"]["time"].append(timeit(knapsack, ps, 100, repeat=2))
    # dijkstra
    vs = [100, 500, 1000, 2000, 4000]
    res["dij"] = {"V": vs, "time": []}
    for v in vs:
        g = random_graph(v, seed=v)
        res["dij"]["time"].append(timeit(dijkstra, g, 0))
    # TSP NN
    ks = [10, 25, 50, 100, 200]
    res["tsp"] = {"k": ks, "time": []}
    g = random_graph(400, seed=5); sp = {u: dijkstra(g, u)[0] for u in g}
    for k in ks:
        stops = random.Random(k).sample(range(1, 400), k)
        res["tsp"]["time"].append(timeit(nearest_neighbor_tsp, stops, DEPOT, sp))
    return res

def full_pipeline_table():
    print("FULL PIPELINE RUNTIME (ms) - small vs larger datasets"); print("-" * 70)
    print(f"{'parcels':>8}{'nodes':>7}{'cap':>6}{'sort':>10}{'knapsack':>11}{'dijkstra':>11}{'tsp':>9}{'route km':>10}")
    rows = []
    for n, v, cap in [(10, 10, 25), (50, 100, 60), (200, 500, 100), (500, 1000, 150), (1000, 2000, 200)]:
        ps, g = random_parcels(n, v, seed=n), random_graph(v, seed=n)
        r = plan_delivery(ps, g, cap, verbose=False); t = r["timings"]
        rows.append((n, v, cap, t))
        print(f"{n:>8}{v:>7}{cap:>6}{t['sort']*1e3:>10.3f}{t['knapsack']*1e3:>11.3f}"
              f"{t['dijkstra']*1e3:>11.3f}{t['tsp']*1e3:>9.3f}{r['length']:>10.1f}")
    print()
    return rows

def charts(res, rows):
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    s = res["sort"]
    for name in ("Merge", "Quick", "Insertion", "Built-in"):
        ax[0][0].plot(s["n"], [t*1e3 for t in s[name]], marker="o", label=name)
    ax[0][0].set(title="Sorting: runtime vs parcels (n)", xlabel="n", ylabel="ms"); ax[0][0].legend()
    ax[0][1].plot(res["knap"]["n"], [t*1e3 for t in res["knap"]["time"]], "o-", color="tab:green")
    ax[0][1].set(title="0/1 Knapsack DP (W=100): runtime vs n", xlabel="n", ylabel="ms")
    ax[1][0].plot(res["dij"]["V"], [t*1e3 for t in res["dij"]["time"]], "o-", color="tab:red")
    ax[1][0].set(title="Dijkstra (single source): runtime vs V", xlabel="V (edges ~ 4V)", ylabel="ms")
    ax[1][1].plot(res["tsp"]["k"], [t*1e3 for t in res["tsp"]["time"]], "o-", color="tab:purple")
    ax[1][1].set(title="Nearest-Neighbour TSP: runtime vs stops (k)", xlabel="k", ylabel="ms")
    for a in ax.flat: a.grid(alpha=.3)
    plt.tight_layout(); plt.savefig("outputs/runtime_charts.png", dpi=130); plt.close()

    # stacked comparison of pipeline steps
    labels = [f"n={n}\nV={v}" for n, v, _, _ in rows]
    bottom = [0]*len(rows)
    plt.figure(figsize=(9, 5))
    for step, c in zip(("sort", "knapsack", "dijkstra", "tsp"), ("tab:blue","tab:green","tab:red","tab:purple")):
        vals = [t[step]*1e3 for *_, t in rows]
        plt.bar(labels, vals, bottom=bottom, label=step, color=c)
        bottom = [b+v for b, v in zip(bottom, vals)]
    plt.title("Full pipeline: runtime of each step"); plt.ylabel("ms"); plt.legend(); plt.grid(axis="y", alpha=.3)
    plt.tight_layout(); plt.savefig("outputs/pipeline_breakdown.png", dpi=130); plt.close()

if __name__ == "__main__":
    run_tests()
    rows = full_pipeline_table()
    res = benchmark()
    print("SORTING RUNTIME (ms)"); print("-" * 50)
    print(f"{'n':>6}" + "".join(f"{k:>12}" for k in ("Merge","Quick","Insertion","Built-in")))
    for i, n in enumerate(res["sort"]["n"]):
        print(f"{n:>6}" + "".join(f"{res['sort'][k][i]*1e3:>12.3f}" for k in ("Merge","Quick","Insertion","Built-in")))
    charts(res, rows)
    print("\nCharts saved: outputs/runtime_charts.png, outputs/pipeline_breakdown.png")
