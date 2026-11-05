"""Phase 6i: does float64 *polar* move the depth wall?

Phase 6h showed the CAIDA "float64 needs MPFR / needs dimension" story
was a Poincare-ball artifact: polar (r, theta) doubles hold radius 54
where the ball caps at ~37.4, and Blasius's 2D adaptive embedding built
natively in float64 polar delivers 100%. Phase 6c's *depth* wall (~50 BFS
levels, dimension-independent; tree4k depth ~76 -> low, tree64k -> ~0,
Athens depth 76) was measured in the ball. Is it also a ball artifact?

Graphs: 6c's uniform random trees (1k/4k/16k/64k, seed 42) - trees, so
exact arithmetic guarantees 100% and every failure is precision - plus
Athens, routed both on its undirected control (pure depth, 6f) and as
the real directed graph. Same seeds and 300 queries as 6c/6f.

Embeddings:
  exact-hp     Blasius adaptive, disk build at enough bits for the
               radius (>= 1000), routed at that precision (strict only).
               Must be 100% on trees: the guarantee check.
  hp->f64      the same, rounded to float64 polar (their protocol).
  polar-f64    Blasius adaptive built natively in float64 polar.
  s3d          6c's fixed-tau 3D Sarkar in the float64 ball (pairing ref).

PREDICTION (recorded before running): polar does NOT break the depth
wall. Radius is unbounded in polar, but theta is resolved only to ~1e-16
absolute: two subtrees diverging at an ancestor of radius r_a differ in
theta by ~e^-r_a and merge once r_a >~ 37 - the ball's radius cap
reappearing as angular resolution. Adaptive lengths on a low-degree tree
are ~1.1 per level (tau = 2 ell(3)), so the polar wall should sit at a
similar or *lower* BFS depth than the ball's ~50. Expect hp->f64 ~
polar-f64 (construction precision no longer the issue, representation
is), both collapsing on tree4k+ and Athens; exact-hp 100% on trees.

Results: results/phase6i_polar_depth.csv
Run: uv run python experiments/phase6i_polar_depth.py
"""

import math
import random
import time
from pathlib import Path

import mpmath as mp
import networkx as nx
import pandas as pd
from scipy.stats import binomtest

from compass.embedding import sarkar_nd_coords
from compass.embedding.blasius import (
    FLOAT64,
    _edge_lengths,
    blasius_disk_mp,
    blasius_polar,
    polar_cosh_distance,
    polar_cosh_distance_mp,
    polar_score,
    polar_score_mp,
    spanning_tree,
    to_float64,
)
from compass.geometry.hyperbolic import poincare_distance
from compass.graph import from_networkx, from_osm_graphml
from compass.routing import (
    dijkstra,
    greedy,
    greedy_bidirectional,
    greedy_strict,
    hyperbolic_distance_score,
    reverse_adjacency,
)

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
GRAPHML = ROOT / "data" / "athens_center.graphml"
SEED = 42
N_QUERIES = 300


def undirected(adj: dict) -> dict:
    """6f's undirected control: every edge both ways, min weight."""
    und: dict = {v: dict(nbrs) for v, nbrs in adj.items()}
    for u, nbrs in adj.items():
        for v, w in nbrs.items():
            if u not in adj[v] or w < und[v][u]:
                und[v][u] = w
    return und


def radius_bound(tree) -> float:
    """Upper bound on embedding radius: max root-path sum of edge lengths."""
    tau = _edge_lengths(tree, math)
    R = {tree.root: 0.0}
    for v in tree.order[1:]:
        R[v] = R[tree.parent[v]] + tau[v]
    return max(R.values())


def mcnemar(df, gname, a_name, b_name):
    g = df[df["graph"] == gname]
    a = g[g["algorithm"] == a_name].set_index(["source", "target"])
    b = g[g["algorithm"] == b_name].set_index(["source", "target"])
    if a.empty or b.empty:
        return
    j = a[["success"]].join(b[["success"]], lsuffix="_a", rsuffix="_b")
    w = int((j["success_a"] & ~j["success_b"]).sum())
    lo = int((~j["success_a"] & j["success_b"]).sum())
    p = binomtest(w, w + lo, 0.5).pvalue if w + lo else float("nan")
    print(f"  {gname:<10} {a_name:<18} vs {b_name:<18} {w:>3}/{lo:<3} p={p:.1e}")


def main() -> None:
    graphs = {
        f"tree{k}k": from_networkx(nx.random_labeled_tree(k * 1000, seed=SEED)).adj
        for k in (1, 4, 16, 64)
    }
    athens = from_osm_graphml(GRAPHML).adj
    graphs["athens-und"] = undirected(athens)

    rows, summary = [], []
    for gname, adj in list(graphs.items()) + [("athens-dir", athens)]:
        route_adj = adj
        build_adj = graphs["athens-und"] if gname == "athens-dir" else adj
        tree = spanning_tree(build_adj)
        rb = radius_bound(tree)
        prec = max(1000, int(1.6 * rb / math.log(2)) + 200)

        t0 = time.perf_counter()
        exact, clamped = blasius_disk_mp(build_adj, prec, tree)
        with mp.workprec(prec):
            rmax = float(max(r for r, _ in exact.values()))
        hp64 = to_float64(exact)
        pf64 = blasius_polar(build_adj, FLOAT64, tree)
        s3d = sarkar_nd_coords(build_adj, dim=3, seed=SEED)
        print(
            f"\n=== {gname}: {len(adj)} nodes, BFS depth {tree.depth}, max tdeg "
            f"{tree.max_fanout}, max radius {rmax:.1f}, build {prec} bits "
            f"(clamped {clamped}), {time.perf_counter() - t0:.0f}s"
        )

        radj = reverse_adjacency(route_adj)
        rng = random.Random(SEED)
        nodes = list(route_adj)
        queries = [tuple(rng.sample(nodes, 2)) for _ in range(N_QUERIES)]
        optimal = {q: dijkstra(route_adj, *q).cost for q in queries}

        embs = {
            "exact-hp": (exact, polar_score_mp, polar_cosh_distance_mp, prec),
            "hp->f64": (hp64, polar_score, polar_cosh_distance, None),
            "polar-f64": (pf64, polar_score, polar_cosh_distance, None),
            "s3d": (s3d, hyperbolic_distance_score, poincare_distance, None),
        }
        for ename, (coords, score, dist, p) in embs.items():
            protos = ("strict",) if p else ("strict", "greedy", "bi")
            with mp.workprec(p or 53):
                for proto in protos:
                    for s, t in queries:
                        if proto == "strict":
                            r = greedy_strict(route_adj, coords, s, t, dist)
                        elif proto == "greedy":
                            r = greedy(route_adj, coords, s, t, score=score)
                        else:
                            r = greedy_bidirectional(
                                route_adj, coords, s, t, score=score, radj=radj
                            )
                        rows.append(
                            {
                                "graph": gname,
                                "depth": tree.depth,
                                "max_radius": rmax,
                                "algorithm": f"{proto}/{ename}",
                                "source": s,
                                "target": t,
                                "success": r.success,
                                "nodes_explored": r.nodes_explored,
                                "stretch": r.cost / optimal[(s, t)] if r.success else None,
                            }
                        )
                    g = [
                        x
                        for x in rows
                        if x["graph"] == gname and x["algorithm"] == f"{proto}/{ename}"
                    ]
                    succ = sum(x["success"] for x in g) / len(g)
                    print(f"  {proto + '/' + ename:<18} {succ:7.1%}")
                    summary.append((gname, tree.depth, rmax, f"{proto}/{ename}", succ))

    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "phase6i_polar_depth.csv"
    df.to_csv(out, index=False)

    print("\n=== success vs depth ===")
    piv = pd.DataFrame(
        summary, columns=["graph", "depth", "rmax", "algorithm", "success"]
    ).pivot_table(
        index=["graph", "depth", "rmax"], columns="algorithm", values="success", sort=False
    )
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print((piv * 100).round(1))

    print("\nMcNemar (paired, wins/losses)")
    for gname in df["graph"].unique():
        for proto in ("strict", "greedy", "bi"):
            mcnemar(df, gname, f"{proto}/polar-f64", f"{proto}/s3d")
        mcnemar(df, gname, "strict/hp->f64", "strict/polar-f64")
    print(f"\nraw results written to {out}")


if __name__ == "__main__":
    main()
