"""Phase 6f: directed Athens - the reciprocal-subgraph spanning tree.

Athens is the one benchmark where 3D Sarkar moved nothing (Phase 5h),
and the 4b causal split blamed one-way edges, not crowding. The fix
idea: greedy's delivery fallback is "walk the tree toward the target",
which on a directed graph only exists along tree edges traversable in
the needed direction. So build the spanning tree preferring reciprocal
(two-way) edges - one-way edges become shortcuts the router may take
but never depends on - while keeping exact BFS depths so the radial
budget is unchanged (`reciprocal_bfs_tree`, the bc_bfs_tree pattern).

Step zero is the reciprocity census: how much of Athens is two-way,
and is the reciprocal subgraph connected enough to carry a tree?

Predictions recorded in advance:

- Census: most directed edges are one-way (Phase 3 noted ~58%), so the
  reciprocal subgraph cannot span the 8.3k-node SCC - expect many
  components and a tree that still needs one-way edges, just far fewer
  than the direction-blind tree.
- rbfs beats blind bfs paired (each reciprocal tree edge restores the
  fallback move in both directions), but absolute success stays low:
  Athens BFS depth ~76 is past the ~50 depth wall (Phase 6c) no matter
  how the tree is oriented.
- The undirected control (same coords, edges traversable both ways)
  isolates the two causes: its failures are pure depth wall, and the
  directed-vs-undirected gap on identical queries is the pure
  directedness cost.
- bi gains more than greedy: halving effective depth to ~38 pulls
  Athens back under the wall (Phase 6c: bi helps near the wall).
- adaptive lengths help nothing or hurt: Athens is deep and low-fan-out,
  and adaptive ignores the global depth budget (tree4k precedent).

Reference baselines (notes): greedy/sarkar 3.0%, bi/sarkar 5-6.3%,
bi/angle/true 45.0%, astar/true 100%.

Results: results/phase6f_directed_athens.csv

Run: uv run python experiments/phase6f_directed_athens.py
"""

import random
import time
from pathlib import Path

import networkx as nx
import pandas as pd
from scipy.stats import binomtest

from compass.embedding import sarkar_nd_coords
from compass.graph import from_osm_graphml, reciprocal_bfs_tree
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


def one_way_tree_edges(tree: dict, adj: dict) -> int:
    return sum(
        1
        for u, nbrs in tree.items()
        for v in nbrs
        if u < v and not (v in adj[u] and u in adj[v])
    )


def census(adj: dict) -> None:
    n = len(adj)
    m = sum(len(nbrs) for nbrs in adj.values())
    recip = sum(1 for u, nbrs in adj.items() for v in nbrs if u in adj[v])
    rsub = nx.Graph(
        (u, v) for u, nbrs in adj.items() for v in nbrs if u in adj[v]
    )
    comps = sorted((len(c) for c in nx.connected_components(rsub)), reverse=True)
    isolated = n - rsub.number_of_nodes()  # nodes with no reciprocal edge at all
    print(
        f"census: {n} nodes, {m} directed edges; "
        f"{recip} reciprocal ({recip / m:.1%}), {m - recip} one-way"
    )
    print(
        f"reciprocal subgraph: {rsub.number_of_nodes()} nodes in "
        f"{len(comps)} components (largest {comps[0]}), "
        f"{isolated} nodes with no two-way edge"
    )


def main() -> None:
    print(f"loading {GRAPHML.name} ...")
    sub = from_osm_graphml(GRAPHML)
    adj = sub.adj
    census(adj)

    trees = {
        "bfs": reciprocal_bfs_tree(adj, prefer_reciprocal=False),
        "rbfs": reciprocal_bfs_tree(adj),
    }
    for tname, tree in trees.items():
        print(f"{tname} tree: {one_way_tree_edges(tree, adj)} one-way tree edges")

    t0 = time.perf_counter()
    embeddings = {
        "s3d-bfs": sarkar_nd_coords(adj, dim=3, seed=SEED, tree_adj=trees["bfs"]),
        "s3d-rbfs": sarkar_nd_coords(adj, dim=3, seed=SEED, tree_adj=trees["rbfs"]),
        "s3d-rbfs-ada": sarkar_nd_coords(
            adj, dim=3, seed=SEED, tree_adj=trees["rbfs"], adaptive=True
        ),
    }
    print(f"embeddings: {time.perf_counter() - t0:.0f}s")

    radj = reverse_adjacency(adj)
    # undirected control: same coords, every edge traversable both ways
    und: dict = {v: dict(nbrs) for v, nbrs in adj.items()}
    for u, nbrs in adj.items():
        for v, w in nbrs.items():
            if u not in adj[v] or w < und[v][u]:
                und[v][u] = w

    rng = random.Random(SEED)
    nodes = list(adj)
    queries = [tuple(rng.sample(nodes, 2)) for _ in range(N_QUERIES)]
    optimal: dict = {}
    optimal_und: dict = {}

    rows = []

    def run(name, fn, denom=optimal):
        for q in queries:
            r = fn(*q)
            if name == "dijkstra":
                optimal[q] = r.cost
            elif name == "dijkstra-und":
                optimal_und[q] = r.cost
            rows.append(
                {
                    "graph": "athens",
                    "algorithm": name,
                    "source": q[0],
                    "target": q[1],
                    "success": r.success,
                    "nodes_explored": r.nodes_explored,
                    "stretch": r.cost / denom[q] if r.success else None,
                }
            )

    run("dijkstra", lambda s, t: dijkstra(adj, s, t))
    run("greedy/true", lambda s, t: greedy(adj, sub.coords, s, t, score=angle_score))
    run(
        "bi/true",
        lambda s, t: greedy_bidirectional(
            adj, sub.coords, s, t, score=angle_score, radj=radj
        ),
    )
    for ename, coords in embeddings.items():
        run(
            f"greedy/{ename}",
            lambda s, t, c=coords: greedy(adj, c, s, t, score=hyperbolic_distance_score),
        )
        run(
            f"bi/{ename}",
            lambda s, t, c=coords: greedy_bidirectional(
                adj, c, s, t, score=hyperbolic_distance_score, radj=radj
            ),
        )

    run("dijkstra-und", lambda s, t: dijkstra(und, s, t), denom=optimal_und)
    for proto, fn in {
        "u-greedy/s3d-rbfs": lambda s, t: greedy(
            und, embeddings["s3d-rbfs"], s, t, score=hyperbolic_distance_score
        ),
        "u-bi/s3d-rbfs": lambda s, t: greedy_bidirectional(
            und, embeddings["s3d-rbfs"], s, t, score=hyperbolic_distance_score, radj=und
        ),
    }.items():
        run(proto, fn, denom=optimal_und)

    df = pd.DataFrame(rows)
    header = f"{'algorithm':<20} {'success':>8} {'explored':>9} {'stretch':>8}"
    print(f"\n{header}")
    print("-" * len(header))
    for name in df["algorithm"].unique():
        p = df[df["algorithm"] == name]
        ok = p[p["success"]]
        print(
            f"{name:<20} {p['success'].mean():>7.1%} "
            f"{p['nodes_explored'].mean():>9.0f} {ok['stretch'].mean():>8.2f}"
        )

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "phase6f_directed_athens.csv"
    df.to_csv(out, index=False)

    print("\nMcNemar exact (paired, same queries)")
    pairs = [
        ("greedy/s3d-rbfs", "greedy/s3d-bfs"),
        ("bi/s3d-rbfs", "bi/s3d-bfs"),
        ("greedy/s3d-rbfs-ada", "greedy/s3d-rbfs"),
        ("bi/s3d-rbfs-ada", "bi/s3d-rbfs"),
        ("u-greedy/s3d-rbfs", "greedy/s3d-rbfs"),
        ("u-bi/s3d-rbfs", "bi/s3d-rbfs"),
        ("bi/s3d-rbfs", "bi/true"),
    ]
    for a_name, b_name in pairs:
        a = df[df["algorithm"] == a_name].set_index(["source", "target"])
        b = df[df["algorithm"] == b_name].set_index(["source", "target"])
        j = a[["success"]].join(b[["success"]], lsuffix="_a", rsuffix="_b")
        wins = int((j["success_a"] & (~j["success_b"])).sum())
        losses = int(((~j["success_a"]) & j["success_b"]).sum())
        verdict = "n/a" if wins + losses == 0 else (
            f"p={binomtest(wins, wins + losses, 0.5).pvalue:.2e}"
        )
        print(f"  {a_name} vs {b_name}: wins={wins:>3} losses={losses:>3}  {verdict}")

    print(f"\nraw results written to {out}")


if __name__ == "__main__":
    main()
