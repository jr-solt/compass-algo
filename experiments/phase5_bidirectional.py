"""Phase 5: bidirectional greedy - source->target and target->source at once.

Two greedy walkers run in alternation, the backward one on the reversed
adjacency; the query succeeds when the fronts meet (arrival is a special
case of meeting). Greedy failures are direction-dependent - a local
minimum that traps source->target often does not trap target->source,
especially on one-way streets - so success should be at least the better
single direction, for at most 2x exploration.

Where the gains are predicted, from the measured failure causes:

- Athens (58% one-way edges, greedy/angle-true 25.7%, greedy/sarkar 3.0%)
- ba8k / hk8k (tau-crowding dropped greedy/sarkar to 70-80%)

Same seeds and query counts as Phases 3/4, and unidirectional greedy is
re-run here so every comparison row is in one CSV.

Results: results/phase5_bidirectional.csv

Run: uv run python experiments/phase5_bidirectional.py
"""

import random
import time
from pathlib import Path

import networkx as nx
import pandas as pd

from compass.embedding import sarkar_coords
from compass.graph import from_networkx, from_osm_graphml, hyperbolic_geometric_graph
from compass.routing import (
    angle_score,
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


def bench(rows: list, gname: str, sub, embeddings: dict) -> None:
    """embeddings: name -> (coords, score). Runs dijkstra + greedy + bi per embedding."""
    radj = reverse_adjacency(sub.adj)
    rng = random.Random(SEED)
    nodes = list(sub.adj)
    queries = [tuple(rng.sample(nodes, 2)) for _ in range(N_QUERIES)]
    optimal = {}

    def run(name, fn):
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
                    "backtracks": r.backtracks,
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
    header = (
        f"{'algorithm':<22} {'success':>8} {'explored':>9} {'stretch':>8} {'ms':>7}"
    )
    print(header)
    print("-" * len(header))
    for name in part["algorithm"].unique():
        p = part[part["algorithm"] == name]
        ok = p[p["success"]]
        print(
            f"{name:<22} {p['success'].mean():>7.1%} {p['nodes_explored'].mean():>9.0f} "
            f"{ok['stretch'].mean():>8.2f} {p['ms'].mean():>7.1f}"
        )


def main() -> None:
    rows: list = []

    print(f"\n=== athens: loading {GRAPHML.name} ===")
    sub = from_osm_graphml(GRAPHML)
    print(f"largest SCC: {len(sub.adj)} nodes")
    skr = sarkar_coords(sub.adj)
    bench(
        rows,
        "athens",
        sub,
        {
            "angle-true": (sub.coords, angle_score),
            "sarkar": (skr, hyperbolic_distance_score),
        },
    )

    graphs = {
        "ba1k": nx.barabasi_albert_graph(1000, 2, seed=SEED),
        "hk1k": nx.powerlaw_cluster_graph(1000, 2, 0.3, seed=SEED),
        "ba8k": nx.barabasi_albert_graph(8000, 2, seed=SEED),
        "hk8k": nx.powerlaw_cluster_graph(8000, 2, 0.3, seed=SEED),
        "pso2k": hyperbolic_geometric_graph(n=2000, gamma=2.5, avg_degree=6.0, seed=SEED),
    }
    for gname, graph in graphs.items():
        sub = from_networkx(graph)
        print(f"\n=== {gname}: {len(sub.adj)} nodes ===")
        embeddings = {"sarkar": (sarkar_coords(sub.adj), hyperbolic_distance_score)}
        if gname == "pso2k":
            truth = {node: pos for node, pos in graph.nodes(data="pos")}
            embeddings["truth-hyp"] = (truth, hyperbolic_distance_score)
        bench(rows, gname, sub, embeddings)

    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "phase5_bidirectional.csv"
    df.to_csv(out, index=False)
    print(f"\nraw results written to {out}")


if __name__ == "__main__":
    main()
