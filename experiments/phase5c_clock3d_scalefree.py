"""Phase 5c: the two-pass 3D clock on scale-free graphs, vs Sarkar.

clock3d needs two inputs that abstract scale-free benchmarks lack:

- a base map for xz ("physical direction"): no geography exists, so the
  best available Euclidean map is used - landmark MDS, the Phase 4
  Euclidean contender. lmds16 alone is therefore the exact ablation
  control: any difference is the dial channel's causal contribution.
- real edge weights for the dial: the Phase 4 graphs are unit-weight, so
  every edge reads the same dial and the y channel collapses to zero -
  clock3d *provably equals its base map there*. This run verifies that
  degeneracy empirically, then adds the one graph where the dial has
  genuine distances to encode: pso2k-w, the same PSO graph with each
  edge weighted by the true hyperbolic distance between its endpoints.

Protocols: greedy and bidirectional (Phase 5 default), dijkstra for
stretch. Scores: hyperbolic for sarkar/truth, Euclidean distance for
lmds/c3d (the Phase 4 convention), plus an angle-score c3d variant on
pso2k-w. McNemar exact tests on the non-degenerate comparisons.

Results: results/phase5c_clock3d_scalefree.csv

Run: uv run python experiments/phase5c_clock3d_scalefree.py
"""

import random
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from compass.embedding import clock3d_coords, landmark_mds_coords, sarkar_coords
from compass.geometry.hyperbolic import poincare_distance
from compass.graph import from_networkx, hyperbolic_geometric_graph
from compass.routing import (
    angle_score,
    dijkstra,
    distance_score,
    greedy,
    greedy_bidirectional,
    hyperbolic_distance_score,
    reverse_adjacency,
)

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
SEED = 42
N_QUERIES = 300


def graphs() -> dict[str, nx.Graph]:
    pso = hyperbolic_geometric_graph(n=2000, gamma=2.5, avg_degree=6.0, seed=SEED)
    pso_w = pso.copy()
    for u, v in pso_w.edges:
        pso_w.edges[u, v]["weight"] = poincare_distance(
            pso_w.nodes[u]["pos"], pso_w.nodes[v]["pos"]
        )
    return {
        "ba1k": nx.barabasi_albert_graph(1000, 2, seed=SEED),
        "hk1k": nx.powerlaw_cluster_graph(1000, 2, 0.3, seed=SEED),
        "ba8k": nx.barabasi_albert_graph(8000, 2, seed=SEED),
        "hk8k": nx.powerlaw_cluster_graph(8000, 2, 0.3, seed=SEED),
        "pso2k": pso,
        "pso2k-w": pso_w,
    }


def main() -> None:
    rows = []
    for gname, graph in graphs().items():
        sub = from_networkx(graph)
        print(f"\n=== {gname}: {len(sub.adj)} nodes ===")
        radj = reverse_adjacency(sub.adj)

        lmds = landmark_mds_coords(sub.adj, k=16, seed=SEED)
        c3d = clock3d_coords(sub.adj, lmds, dial_weight=1.0)
        y_spread = float(np.max(np.abs([c3d[v][1] for v in sub.adj])))
        degenerate = y_spread < 1e-9
        if degenerate:
            print("c3d note: unit weights -> dial constant -> y = 0; c3d == lmds16 exactly")

        embeddings = {
            "sarkar": (sarkar_coords(sub.adj), hyperbolic_distance_score),
            "lmds16": (lmds, distance_score),
        }
        if not degenerate:
            embeddings["c3d-dist"] = (c3d, distance_score)
            embeddings["c3d-ang"] = (c3d, angle_score)
        if gname.startswith("pso"):
            truth = {node: pos for node, pos in graph.nodes(data="pos")}
            embeddings["truth-hyp"] = (truth, hyperbolic_distance_score)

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
        for ename, (coords, score) in embeddings.items():
            run(
                f"greedy/{ename}",
                lambda s, t, a=sub.adj, c=coords, sc=score: greedy(a, c, s, t, score=sc),
            )
            run(
                f"bi/{ename}",
                lambda s, t, a=sub.adj, c=coords, sc=score, ra=radj: greedy_bidirectional(
                    a, c, s, t, score=sc, radj=ra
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
    out = RESULTS_DIR / "phase5c_clock3d_scalefree.csv"
    df.to_csv(out, index=False)

    print("\nMcNemar exact on pso2k-w (paired, same queries)")
    part = df[df["graph"] == "pso2k-w"]
    pairs = [
        ("greedy/c3d-dist", "greedy/lmds16"),
        ("bi/c3d-dist", "bi/lmds16"),
        ("greedy/c3d-ang", "greedy/lmds16"),
        ("greedy/sarkar", "greedy/c3d-dist"),
        ("bi/sarkar", "bi/c3d-dist"),
    ]
    for a_name, b_name in pairs:
        a = part[part["algorithm"] == a_name].set_index(["source", "target"])
        b = part[part["algorithm"] == b_name].set_index(["source", "target"])
        j = a[["success"]].join(b[["success"]], lsuffix="_a", rsuffix="_b")
        wins = int((j["success_a"] & (~j["success_b"])).sum())
        losses = int(((~j["success_a"]) & j["success_b"]).sum())
        verdict = "n/a" if wins + losses == 0 else (
            f"p={binomtest(wins, wins + losses, 0.5).pvalue:.2e}"
        )
        print(f"  {a_name:<16} vs {b_name:<14}: wins={wins:>3} losses={losses:>3}  {verdict}")

    print(f"\nraw results written to {out}")


if __name__ == "__main__":
    main()
