"""Phase 6c: the size/depth sweep - where does the float64 wall actually sit?

Two axes, deliberately separated:

- scale axis: BA/HK at 32k and 100k nodes. These stay shallow (BFS depth
  ~7-9 from the hub core) but hub fan-outs grow past 1,000. Tests
  whether 3D keeps holding where 2D degraded (79.7%/70.7% at 8k).
- depth axis: uniform random labeled trees, n = 1k/4k/16k/64k. Their
  diameter grows like sqrt(n), so depth runs ~38 -> ~300 and tau =
  30/depth shrinks toward 0.1. Because they are trees, Kleinberg's
  theorem guarantees 100% delivery at infinite precision - every failure
  on this axis is purely the precision wall, giving the clean
  success-vs-depth curve. (The 4k tree sits at Athens' depth ~76.)

2D rows ride along on both axes: the prediction recorded in advance is
that the depth wall is dimension-independent (depth spends the radial
budget; dimension only buys angular separation), so 2D ~ 3D on trees
while 2D < 3D on the hub graphs. 5D is omitted: no measured fan-out has
exceeded 3D yet, and repulsion codes at 100k hub sizes dominate runtime.

Results: results/phase6c_size_depth.csv

Run: uv run python experiments/phase6c_size_depth.py
"""

import random
import time
from pathlib import Path

import networkx as nx
import pandas as pd

from compass.embedding import sarkar_coords, sarkar_nd_coords
from compass.embedding.sarkar import _approx_center, _bfs_tree
from compass.graph import from_networkx
from compass.routing import (
    dijkstra,
    greedy,
    greedy_bidirectional,
    hyperbolic_distance_score,
    reverse_adjacency,
)

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
SEED = 42
N_QUERIES = 300


def depth_and_fanout(adj: dict) -> tuple[int, int]:
    root = _approx_center(adj)
    children, parent, order = _bfs_tree(adj, root)
    depth = {root: 0}
    dmax = 0
    for v in order[1:]:
        depth[v] = depth[parent[v]] + 1
        dmax = max(dmax, depth[v])
    fan = max(len(children[v]) + (1 if parent[v] is not None else 0) for v in adj)
    return dmax, fan


def main() -> None:
    graphs = {
        "ba32k": nx.barabasi_albert_graph(32_000, 2, seed=SEED),
        "hk32k": nx.powerlaw_cluster_graph(32_000, 2, 0.3, seed=SEED),
        "ba100k": nx.barabasi_albert_graph(100_000, 2, seed=SEED),
        "tree1k": nx.random_labeled_tree(1_000, seed=SEED),
        "tree4k": nx.random_labeled_tree(4_000, seed=SEED),
        "tree16k": nx.random_labeled_tree(16_000, seed=SEED),
        "tree64k": nx.random_labeled_tree(64_000, seed=SEED),
    }
    rows = []
    for gname, graph in graphs.items():
        sub = from_networkx(graph)
        radj = reverse_adjacency(sub.adj)
        dmax, fan = depth_and_fanout(sub.adj)

        t0 = time.perf_counter()
        embeddings = {
            "s2d": sarkar_coords(sub.adj),
            "s3d": sarkar_nd_coords(sub.adj, dim=3, seed=SEED),
        }
        print(
            f"\n=== {gname}: {len(sub.adj)} nodes, depth {dmax} "
            f"(tau {30 / dmax:.2f}), max fan-out {fan}; "
            f"embeddings {time.perf_counter() - t0:.0f}s ==="
        )

        rng = random.Random(SEED)
        nodes = list(sub.adj)
        queries = [tuple(rng.sample(nodes, 2)) for _ in range(N_QUERIES)]
        optimal = {}

        def run(name, fn, gname=gname, dmax=dmax, fan=fan, queries=queries, optimal=optimal):
            for q in queries:
                r = fn(*q)
                if name == "dijkstra":
                    optimal[q] = r.cost
                rows.append(
                    {
                        "graph": gname,
                        "depth": dmax,
                        "max_fanout": fan,
                        "algorithm": name,
                        "source": q[0],
                        "target": q[1],
                        "success": r.success,
                        "nodes_explored": r.nodes_explored,
                        "stretch": r.cost / optimal[q] if r.success else None,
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
        header = f"{'algorithm':<12} {'success':>8} {'explored':>9} {'stretch':>8}"
        print(header)
        print("-" * len(header))
        for name in part["algorithm"].unique():
            p = part[part["algorithm"] == name]
            ok = p[p["success"]]
            print(
                f"{name:<12} {p['success'].mean():>7.1%} "
                f"{p['nodes_explored'].mean():>9.0f} {ok['stretch'].mean():>8.2f}"
            )

    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "phase6c_size_depth.csv"
    df.to_csv(out, index=False)

    print("\n=== success vs depth (the wall) ===")
    summary = (
        df[df["algorithm"].str.startswith(("greedy/", "bi/"))]
        .groupby(["graph", "depth", "max_fanout", "algorithm"], sort=False)["success"]
        .mean()
        .unstack("algorithm")
    )
    print(summary.round(3).to_string())

    print(f"\nraw results written to {out}")


if __name__ == "__main__":
    main()
