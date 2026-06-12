"""Phase 5h: d-dimensional Sarkar - spherical fan-out vs the crowding ceiling.

The last live embedding idea: the radial precision budget (depth * tau
<= ~30) is dimension-independent, but sibling *separation* at a given
tau grows with dimension - a sphere has far more angular room than a
circle. Crowding is the measured cause of the 8k ceiling (Phase 4) and
one of Athens' two failure causes (Phase 4b; the other, one-way edges,
no geometry can fix - Athens is the differential diagnostic).

Embeddings: sarkar (2D control), s3d, s5d. Same graphs, queries, and
protocols as Phase 5; hyperbolic distance score (Phase 5d); McNemar
exact, nd vs 2d, inline.

Results: results/phase5h_sarkar_nd.csv

Run: uv run python experiments/phase5h_sarkar_nd.py
"""

import random
import time
from pathlib import Path

import networkx as nx
import pandas as pd
from scipy.stats import binomtest

from compass.embedding import sarkar_coords, sarkar_nd_coords
from compass.graph import from_networkx, from_osm_graphml, hyperbolic_geometric_graph
from compass.routing import (
    dijkstra,
    greedy,
    greedy_bidirectional,
    hyperbolic_distance_score,
    reverse_adjacency,
)

ROOT = Path(__file__).resolve().parent.parent
GRAPHML = ROOT / "data" / "athens_center.graphml"
RESULTS_DIR = ROOT / "results"
SEED = 42
N_QUERIES = 300


def main() -> None:
    subs = {}
    for gname, graph in {
        "ba1k": nx.barabasi_albert_graph(1000, 2, seed=SEED),
        "hk1k": nx.powerlaw_cluster_graph(1000, 2, 0.3, seed=SEED),
        "ba8k": nx.barabasi_albert_graph(8000, 2, seed=SEED),
        "hk8k": nx.powerlaw_cluster_graph(8000, 2, 0.3, seed=SEED),
        "pso2k": hyperbolic_geometric_graph(n=2000, gamma=2.5, avg_degree=6.0, seed=SEED),
    }.items():
        subs[gname] = from_networkx(graph)
    print(f"loading {GRAPHML.name} ...")
    subs["athens"] = from_osm_graphml(GRAPHML)

    rows = []
    for gname, sub in subs.items():
        print(f"\n=== {gname}: {len(sub.adj)} nodes ===")
        radj = reverse_adjacency(sub.adj)

        t0 = time.perf_counter()
        embeddings = {
            "sarkar": sarkar_coords(sub.adj),
            "s3d": sarkar_nd_coords(sub.adj, dim=3, seed=SEED),
            "s5d": sarkar_nd_coords(sub.adj, dim=5, seed=SEED),
        }
        print(f"embeddings: {time.perf_counter() - t0:.2f}s")

        rng = random.Random(SEED)
        nodes = list(sub.adj)
        queries = [tuple(rng.sample(nodes, 2)) for _ in range(N_QUERIES)]
        optimal = {}

        def run(name, fn, gname=gname, queries=queries, optimal=optimal):
            for q in queries:
                t0 = time.perf_counter()
                r = fn(*q)
                ms = (time.perf_counter() - t0) * 1000
                if name == "dijkstra":
                    optimal[q] = r.cost
                rows.append(
                    {
                        "graph": gname,
                        "algorithm": name,
                        "source": q[0],
                        "target": q[1],
                        "success": r.success,
                        "nodes_explored": r.nodes_explored,
                        "stretch": r.cost / optimal[q] if r.success else None,
                        "ms": ms,
                    }
                )

        run("dijkstra", lambda s, t, a=sub.adj: dijkstra(a, s, t))
        for ename, coords in embeddings.items():
            run(
                f"greedy/{ename}",
                lambda s, t, a=sub.adj, c=coords: greedy(
                    a, c, s, t, score=hyperbolic_distance_score
                ),
            )
            run(
                f"bi/{ename}",
                lambda s, t, a=sub.adj, c=coords, ra=radj: greedy_bidirectional(
                    a, c, s, t, score=hyperbolic_distance_score, radj=ra
                ),
            )

        part = pd.DataFrame([r for r in rows if r["graph"] == gname])
        header = f"{'algorithm':<16} {'success':>8} {'explored':>9} {'stretch':>8} {'ms':>7}"
        print(header)
        print("-" * len(header))
        for name in part["algorithm"].unique():
            p = part[part["algorithm"] == name]
            ok = p[p["success"]]
            print(
                f"{name:<16} {p['success'].mean():>7.1%} {p['nodes_explored'].mean():>9.0f} "
                f"{ok['stretch'].mean():>8.2f} {p['ms'].mean():>7.1f}"
            )

    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "phase5h_sarkar_nd.csv"
    df.to_csv(out, index=False)

    print("\nMcNemar exact: d-dimensional vs 2D sarkar (paired, same queries)")
    for gname in subs:
        part = df[df["graph"] == gname]
        for ename in ("s3d", "s5d"):
            for proto in ("greedy", "bi"):
                a = part[part["algorithm"] == f"{proto}/{ename}"].set_index(["source", "target"])
                b = part[part["algorithm"] == f"{proto}/sarkar"].set_index(["source", "target"])
                j = a[["success"]].join(b[["success"]], lsuffix="_n", rsuffix="_2")
                wins = int((j["success_n"] & (~j["success_2"])).sum())
                losses = int(((~j["success_n"]) & j["success_2"]).sum())
                verdict = "n/a" if wins + losses == 0 else (
                    f"p={binomtest(wins, wins + losses, 0.5).pvalue:.2e}"
                )
                print(
                    f"  {gname:>6} {proto}/{ename}: wins={wins:>3} losses={losses:>3}  {verdict}"
                )

    print(f"\nraw results written to {out}")


if __name__ == "__main__":
    main()
