"""Phase 6d: the real Internet - CAIDA AS graph, head-to-head with the literature.

as-caida20071105 (26,475 ASes; the exact snapshot in Blasius et al.'s
Table 1, where their adaptive embedding scores 100% success / stretch
1.074 built with 300-digit MPFR, and 100% / 1.098 after rounding to
doubles). Our question: what do float64-end-to-end constructions get on
the same graph - no delivery guarantee, no extended precision?

Relationship labels are ignored and the graph is treated as undirected
(every AS link carries traffic both ways), largest connected component,
hop metric - matching their setup. Expected geometry: depth ~5-7 (well
inside the depth wall), hub fan-out ~2,600 (past 3D's measured ~600
crowding onset, so 5D should matter - the Phase 6c ladder).

Embeddings: s2d / s3d / s5d, plus s3d on the depth-preserving bc_bfs
tree (the free stretch lever). Greedy + bidirectional; 300 seed-42
queries; dijkstra for stretch.

Data: data/as-caida20071105.txt (SNAP; see notes for fetch command).
Results: results/phase6d_caida.csv

Run: uv run python experiments/phase6d_caida.py
"""

import random
import time
from pathlib import Path

import networkx as nx
import pandas as pd

from compass.embedding import sarkar_coords, sarkar_nd_coords
from compass.embedding.sarkar import _approx_center, _bfs_tree
from compass.graph import Substrate, bc_bfs_tree
from compass.routing import (
    dijkstra,
    greedy,
    greedy_bidirectional,
    hyperbolic_distance_score,
    reverse_adjacency,
)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "as-caida20071105.txt"
RESULTS_DIR = ROOT / "results"
SEED = 42
N_QUERIES = 300


def load_caida(path: Path) -> Substrate:
    graph = nx.Graph()
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            u, v = line.split()[:2]
            if u != v:
                graph.add_edge(int(u), int(v))
    largest = max(nx.connected_components(graph), key=len)
    graph = graph.subgraph(largest)
    adj: dict = {v: {} for v in graph.nodes}
    for u, v in graph.edges:
        adj[u][v] = 1.0
        adj[v][u] = 1.0
    return Substrate(adj=adj)


def main() -> None:
    sub = load_caida(DATA)
    radj = reverse_adjacency(sub.adj)
    n = len(sub.adj)
    m = sum(len(nbrs) for nbrs in sub.adj.values()) // 2

    root = _approx_center(sub.adj)
    children, parent, order = _bfs_tree(sub.adj, root)
    depth = {root: 0}
    dmax = 0
    for v in order[1:]:
        depth[v] = depth[parent[v]] + 1
        dmax = max(dmax, depth[v])
    fan = max(len(children[v]) + (1 if parent[v] is not None else 0) for v in sub.adj)
    print(f"as-caida20071105: {n} nodes, {m} edges, depth {dmax}, max fan-out {fan}")

    t0 = time.perf_counter()
    embeddings = {
        "s2d": (sarkar_coords(sub.adj), None),
        "s3d": (sarkar_nd_coords(sub.adj, dim=3, seed=SEED), None),
        "s5d": (sarkar_nd_coords(sub.adj, dim=5, seed=SEED), None),
    }
    print(f"sarkar embeddings: {time.perf_counter() - t0:.0f}s")
    t0 = time.perf_counter()
    tree = bc_bfs_tree(sub.adj, k_samples=256, seed=SEED)
    embeddings["s3d-bcbfs"] = (
        sarkar_nd_coords(sub.adj, dim=3, seed=SEED, tree_adj=tree),
        None,
    )
    print(f"bcbfs tree + embedding: {time.perf_counter() - t0:.0f}s")

    rng = random.Random(SEED)
    nodes = list(sub.adj)
    queries = [tuple(rng.sample(nodes, 2)) for _ in range(N_QUERIES)]
    optimal = {}
    rows = []

    def run(name, fn):
        for q in queries:
            r = fn(*q)
            if name == "dijkstra":
                optimal[q] = r.cost
            rows.append(
                {
                    "algorithm": name,
                    "source": q[0],
                    "target": q[1],
                    "success": r.success,
                    "nodes_explored": r.nodes_explored,
                    "stretch": r.cost / optimal[q] if r.success else None,
                }
            )

    run("dijkstra", lambda s, t: dijkstra(sub.adj, s, t))
    for ename, (coords, _) in embeddings.items():
        run(
            f"greedy/{ename}",
            lambda s, t, c=coords: greedy(sub.adj, c, s, t, score=hyperbolic_distance_score),
        )
        run(
            f"bi/{ename}",
            lambda s, t, c=coords: greedy_bidirectional(
                sub.adj, c, s, t, score=hyperbolic_distance_score, radj=radj
            ),
        )

    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "phase6d_caida.csv"
    df.to_csv(out, index=False)

    print(f"\nas-caida, {n} nodes, {N_QUERIES} queries, seed {SEED}\n")
    header = f"{'algorithm':<18} {'success':>8} {'explored':>9} {'stretch':>8}"
    print(header)
    print("-" * len(header))
    for name in df["algorithm"].unique():
        p = df[df["algorithm"] == name]
        ok = p[p["success"]]
        print(
            f"{name:<18} {p['success'].mean():>7.1%} "
            f"{p['nodes_explored'].mean():>9.0f} {ok['stretch'].mean():>8.2f}"
        )

    print("\nreference (Blasius et al., JEA 2020, same graph): adaptive 2D embedding,")
    print("guaranteed delivery: 100% / stretch 1.074 (300-digit MPFR construction);")
    print("100% / 1.098 after rounding coordinates to doubles.")
    print(f"\nraw results written to {out}")


if __name__ == "__main__":
    main()
