"""Phase 5f: compass greedy on the topology-plane 3D embedding of Athens.

User spec ("same concept, but fuck it up a bit"): the xz plane is no
longer the original map - nodes are laid out by *pure connectivity*
(force-directed spring layout, weights deliberately ignored), so paths
serve only as connective tissue between clearly separated clusters and
the node cloud is the plane a Delaunay triangulation would triangulate.
Distance is cut from the plane entirely and the full road length lands
on the y axis: |y_v - y_u| = w, solved by the Phase 5e sign-iteration
least squares. At each node the router recalculates the 3D vector to the
target and takes the angularly closest edge (compass), with the distance
score as comparison.

Ablation structure: topo2d (the spring plane alone) isolates what pure
interconnection geometry is worth; topo3d - topo2d is the causal
contribution of the distance axis; true2d is the geography reference.

Expectation recorded in advance: Phase 3 says manufactured Euclidean
planes scramble the local structure greedy needs (LMDS 3%, KK inverted),
so topo2d should sit far below true2d's 25.7/45.0; whether the metric y
axis recovers anything on top is the genuine unknown.

Results: results/phase5f_topology_plane.csv

Run: uv run python experiments/phase5f_topology_plane.py
"""

import random
import time
from pathlib import Path

import networkx as nx
import pandas as pd
from scipy.stats import binomtest

from compass.embedding import relief_coords, spring_coords
from compass.graph import from_osm_graphml
from compass.routing import (
    angle_score,
    dijkstra,
    distance_score,
    greedy,
    greedy_bidirectional,
    reverse_adjacency,
)

ROOT = Path(__file__).resolve().parent.parent
GRAPHML = ROOT / "data" / "athens_center.graphml"
RESULTS_DIR = ROOT / "results"
SEED = 42
N_QUERIES = 300


def main() -> None:
    print(f"loading {GRAPHML.name} ...")
    sub = from_osm_graphml(GRAPHML)
    print(f"largest SCC: {len(sub.adj)} nodes")
    radj = reverse_adjacency(sub.adj)

    undirected = nx.Graph()
    undirected.add_nodes_from(sub.adj)
    undirected.add_edges_from((u, v) for u, nbrs in sub.adj.items() for v in nbrs)

    t0 = time.perf_counter()
    topo2d = spring_coords(undirected, seed=SEED)
    print(f"spring layout: {time.perf_counter() - t0:.1f}s")
    t0 = time.perf_counter()
    topo3d = relief_coords(sub.adj, topo2d, target="weight", y_scale=1.0)
    print(f"distance-axis solve: {time.perf_counter() - t0:.1f}s")

    embeddings = {"true2d": sub.coords, "topo2d": topo2d, "topo3d": topo3d}
    scores = {"ang": angle_score, "dist": distance_score}

    rng = random.Random(SEED)
    nodes = list(sub.adj)
    queries = [tuple(rng.sample(nodes, 2)) for _ in range(N_QUERIES)]
    optimal = {}
    rows = []

    def run(name, fn):
        for q in queries:
            t0 = time.perf_counter()
            r = fn(*q)
            ms = (time.perf_counter() - t0) * 1000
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
                    "ms": ms,
                }
            )

    run("dijkstra", lambda s, t: dijkstra(sub.adj, s, t))
    for ename, coords in embeddings.items():
        for sname, score in scores.items():
            run(
                f"greedy-{sname}/{ename}",
                lambda s, t, c=coords, sc=score: greedy(sub.adj, c, s, t, score=sc),
            )
            run(
                f"bi-{sname}/{ename}",
                lambda s, t, c=coords, sc=score: greedy_bidirectional(
                    sub.adj, c, s, t, score=sc, radj=radj
                ),
            )

    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "phase5f_topology_plane.csv"
    df.to_csv(out, index=False)

    print(f"\nathens_center, {len(sub.adj)} nodes, {N_QUERIES} queries, seed {SEED}\n")
    header = f"{'algorithm':<20} {'success':>8} {'explored':>9} {'stretch':>8} {'ms':>7}"
    print(header)
    print("-" * len(header))
    for name in df["algorithm"].unique():
        p = df[df["algorithm"] == name]
        ok = p[p["success"]]
        print(
            f"{name:<20} {p['success'].mean():>7.1%} {p['nodes_explored'].mean():>9.0f} "
            f"{ok['stretch'].mean():>8.2f} {p['ms'].mean():>7.1f}"
        )

    print("\nMcNemar exact (paired, same queries)")
    pairs = []
    for proto in ("greedy", "bi"):
        for sname in ("ang", "dist"):
            pairs.append((f"{proto}-{sname}/topo3d", f"{proto}-{sname}/topo2d"))
            pairs.append((f"{proto}-{sname}/topo3d", f"{proto}-{sname}/true2d"))
    for a_name, b_name in pairs:
        a = df[df["algorithm"] == a_name].set_index(["source", "target"])
        b = df[df["algorithm"] == b_name].set_index(["source", "target"])
        j = a[["success"]].join(b[["success"]], lsuffix="_a", rsuffix="_b")
        wins = int((j["success_a"] & (~j["success_b"])).sum())
        losses = int(((~j["success_a"]) & j["success_b"]).sum())
        verdict = "n/a" if wins + losses == 0 else (
            f"p={binomtest(wins, wins + losses, 0.5).pvalue:.2e}"
        )
        print(f"  {a_name:<20} vs {b_name:<20}: wins={wins:>3} losses={losses:>3}  {verdict}")

    print(f"\nraw results written to {out}")


if __name__ == "__main__":
    main()
