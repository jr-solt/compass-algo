"""Phase 5g: weighted Sarkar - edge weights as radial step lengths.

The open item since Phase 4, and the hyperbolic version of the user's
lift concept with every component pointed the right way (Phase 5f
discussion): connectivity layout in the geometry with exponential room,
each edge's weight stretching its own radial geodesic (not one shared
axis), routed by hyperbolic distance (not compass), bidirectionally.

Testbeds where weights have real content:

- pso2k-w: the PSO graph with true hyperbolic edge lengths. Unweighted
  Sarkar already delivers 98.3% here but at stretch 1.20 vs truth's 1.02
  (weighted dijkstra optimum) - the gap *is* the metric dishonesty of
  fixed steps, so stretch is the headline metric, tested with a paired
  sign test on queries both variants deliver.
- athens: for the record; the 58% one-way edges that break tree
  delivery are untouched by step lengths, so expect no rescue.

Variants: linear (metric-honest) and log (heavy-tail compression, the
better fit for Athens' 10-1000 m weights). McNemar on success inline.

Results: results/phase5g_weighted_sarkar.csv

Run: uv run python experiments/phase5g_weighted_sarkar.py
"""

import random
import time
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest

from compass.embedding import sarkar_coords, weighted_sarkar_coords
from compass.geometry.hyperbolic import poincare_distance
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


def pso_weighted():
    pso = hyperbolic_geometric_graph(n=2000, gamma=2.5, avg_degree=6.0, seed=SEED)
    for u, v in pso.edges:
        pso.edges[u, v]["weight"] = poincare_distance(pso.nodes[u]["pos"], pso.nodes[v]["pos"])
    return pso


def main() -> None:
    rows = []
    subs = {}

    pso = pso_weighted()
    subs["pso2k-w"] = (from_networkx(pso), pso)
    print(f"loading {GRAPHML.name} ...")
    subs["athens"] = (from_osm_graphml(GRAPHML), None)

    for gname, (sub, graph) in subs.items():
        print(f"\n=== {gname}: {len(sub.adj)} nodes ===")
        radj = reverse_adjacency(sub.adj)

        t0 = time.perf_counter()
        embeddings = {
            "sarkar": sarkar_coords(sub.adj),
            "wsark-lin": weighted_sarkar_coords(sub.adj, scale="linear"),
            "wsark-log": weighted_sarkar_coords(sub.adj, scale="log"),
        }
        if graph is not None:
            embeddings["truth"] = {node: pos for node, pos in graph.nodes(data="pos")}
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
        header = f"{'algorithm':<18} {'success':>8} {'explored':>9} {'stretch':>8} {'ms':>7}"
        print(header)
        print("-" * len(header))
        for name in part["algorithm"].unique():
            p = part[part["algorithm"] == name]
            ok = p[p["success"]]
            print(
                f"{name:<18} {p['success'].mean():>7.1%} {p['nodes_explored'].mean():>9.0f} "
                f"{ok['stretch'].mean():>8.2f} {p['ms'].mean():>7.1f}"
            )

    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "phase5g_weighted_sarkar.csv"
    df.to_csv(out, index=False)

    print("\npaired tests: wsark vs unweighted sarkar (same queries)")
    for gname in subs:
        part = df[df["graph"] == gname]
        for ename in ("wsark-lin", "wsark-log"):
            for proto in ("greedy", "bi"):
                a = part[part["algorithm"] == f"{proto}/{ename}"].set_index(["source", "target"])
                b = part[part["algorithm"] == f"{proto}/sarkar"].set_index(["source", "target"])
                j = a[["success", "stretch"]].join(
                    b[["success", "stretch"]], lsuffix="_w", rsuffix="_u"
                )
                wins = int((j["success_w"] & (~j["success_u"])).sum())
                losses = int(((~j["success_w"]) & j["success_u"]).sum())
                p_succ = (
                    "n/a" if wins + losses == 0
                    else f"{binomtest(wins, wins + losses, 0.5).pvalue:.2e}"
                )
                both = j[j["success_w"] & j["success_u"]]
                better = int((both["stretch_w"] < both["stretch_u"] - 1e-12).sum())
                worse = int((both["stretch_w"] > both["stretch_u"] + 1e-12).sum())
                p_str = (
                    "n/a" if better + worse == 0
                    else f"{binomtest(better, better + worse, 0.5).pvalue:.2e}"
                )
                print(
                    f"  {gname:>7} {proto}/{ename}: success +{wins}/-{losses} (p={p_succ}); "
                    f"stretch better/worse {better}/{worse} (p={p_str})"
                )

    print(f"\nraw results written to {out}")


if __name__ == "__main__":
    main()
