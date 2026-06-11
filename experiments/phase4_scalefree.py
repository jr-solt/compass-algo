"""Phase 4: routing on scale-free graphs - hyperbolic vs Euclidean embeddings.

The domain where embeddings have no geometric competitor: scale-free
graphs carry no raw coordinates, so A* has nothing admissible to work
with and every router consumes manufactured geometry.

Graphs (hop metric, weight 1):

- ba1k / ba8k    -- Barabasi-Albert m=2 (standard scale-free benchmark)
- hk1k / hk8k    -- Holme-Kim m=2 p=0.3 (BA + triadic closure: clustering)
- pso2k          -- hyperbolic geometric graph (Krioukov): power-law plus
                    ground-truth hyperbolic coordinates ("true" analog)

Embeddings: Sarkar hyperbolic (greedy on poincare distance), landmark MDS
k=16 and clock-dial (Euclidean distance score; the Phase 3 contenders),
Kamada-Kawai at n=1k only (all-pairs cost), and on pso2k the ground-truth
coordinates. Literature bar (Boguna-Papadopoulos-Krioukov 2010): ~97%
greedy success, stretch ~1.1 on the Internet AS graph.

Results: results/phase4_scalefree.csv

Run: uv run python experiments/phase4_scalefree.py
"""

import random
import time
from pathlib import Path

import networkx as nx
import pandas as pd

from compass.embedding import (
    clock_dial_coords,
    kamada_kawai_coords,
    landmark_mds_coords,
    sarkar_coords,
)
from compass.graph import from_networkx, hyperbolic_geometric_graph
from compass.routing import (
    dijkstra,
    distance_score,
    greedy,
    greedy_backtrack,
    hyperbolic_distance_score,
)

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
SEED = 42
N_QUERIES = 300


def graphs() -> dict[str, nx.Graph]:
    return {
        "ba1k": nx.barabasi_albert_graph(1000, 2, seed=SEED),
        "hk1k": nx.powerlaw_cluster_graph(1000, 2, 0.3, seed=SEED),
        "ba8k": nx.barabasi_albert_graph(8000, 2, seed=SEED),
        "hk8k": nx.powerlaw_cluster_graph(8000, 2, 0.3, seed=SEED),
        "pso2k": hyperbolic_geometric_graph(n=2000, gamma=2.5, avg_degree=6.0, seed=SEED),
    }


def main() -> None:
    rows = []
    for gname, graph in graphs().items():
        sub = from_networkx(graph)
        n = len(sub.adj)
        deg = sum(len(v) for v in sub.adj.values()) / n
        print(f"\n=== {gname}: {n} nodes, mean degree {deg:.1f} ===")

        embeddings: dict[str, tuple[dict, object]] = {}
        t0 = time.perf_counter()
        embeddings["sarkar"] = (sarkar_coords(sub.adj), hyperbolic_distance_score)
        print(f"sarkar: {time.perf_counter() - t0:.2f}s")
        t0 = time.perf_counter()
        embeddings["lmds16"] = (landmark_mds_coords(sub.adj, k=16, seed=SEED), distance_score)
        print(f"lmds16: {time.perf_counter() - t0:.2f}s")
        embeddings["cdial"] = (clock_dial_coords(sub.adj, seed=0), distance_score)
        if n <= 1000:
            t0 = time.perf_counter()
            embeddings["kk"] = (kamada_kawai_coords(graph), distance_score)
            print(f"kk: {time.perf_counter() - t0:.2f}s")
        if gname == "pso2k":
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
                f"backtrack/{ename}",
                lambda s, t, a=sub.adj, c=coords, sc=score: greedy_backtrack(
                    a, c, s, t, score=sc
                ),
            )

        part = pd.DataFrame([r for r in rows if r["graph"] == gname])
        for name in part["algorithm"].unique():
            p = part[part["algorithm"] == name]
            ok = p[p["success"]]
            print(
                f"{name:<22} {p['success'].mean():>7.1%} {p['nodes_explored'].mean():>9.0f} "
                f"{ok['stretch'].mean():>8.2f} {p['backtracks'].mean():>11.1f} "
                f"{p['ms'].mean():>7.1f}"
            )

    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "phase4_scalefree.csv"
    df.to_csv(out, index=False)
    print(f"\nraw results written to {out}")


if __name__ == "__main__":
    main()
