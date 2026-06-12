"""Phase 6a: diagnostics batch - replication, strata, tree usage, precision margin.

Four cheap measurements that de-risk the headline before the result-bearing
experiments (BC-trees, size sweep, CAIDA):

- replication: 3D Sarkar greedy/bi on ba8k and hk8k across FIVE graph seeds
  (42-46), not just the seed-42 instance every phase has reused;
- stratified queries: hub (top 1% degree) and leaf (minimum degree) pairs -
  uniform sampling under-tests leaf->leaf, the weakest case for tree
  embeddings;
- tree-vs-shortcut usage: the gatekeeper for the BC-tree experiment - if
  greedy mostly walks the spanning tree, stretch is tree detours and a
  better tree should pay; if it mostly rides shortcuts, stretch is near
  its floor for this family. Also the per-step monotonicity margin
  (min decrease of hyperbolic distance to target), the safety margin
  against coordinate truncation;
- precision: success after rounding coordinates to float32, two ways -
  rounding the float64-budget embedding (the Blasius et al. protocol:
  construction precision > storage precision) and rebuilding with a
  float32-sized budget (tau*depth ~ 14) before rounding, which tests
  whether the budget logic adapts to lower precision.

Results: results/phase6a_diagnostics.csv

Run: uv run python experiments/phase6a_diagnostics.py
"""

import math
import random
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from compass.embedding import sarkar_nd_coords
from compass.embedding.sarkar import _approx_center, _bfs_tree
from compass.geometry.hyperbolic import poincare_distance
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
N_QUERIES = 300
N_STRATUM = 200
GRAPH_SEEDS = (42, 43, 44, 45, 46)
MAX_NORM_32 = 1.0 - 1e-6  # a float32 ball cannot represent points closer to the rim


def round_f32(coords: dict) -> dict:
    out = {}
    for v, p in coords.items():
        q = np.asarray(p, dtype=np.float32).astype(np.float64)
        n = float(np.linalg.norm(q))
        if n >= MAX_NORM_32:
            q = q * (MAX_NORM_32 / n)
        out[v] = q
    return out


def path_diagnostics(path: list, coords: dict, tree_edges: set) -> tuple[float, float]:
    """(fraction of steps on the spanning tree, min per-step distance decrease)."""
    target_pos = coords[path[-1]]
    on_tree = 0
    margin = math.inf
    d_prev = poincare_distance(coords[path[0]], target_pos)
    for u, v in zip(path, path[1:], strict=False):
        if (u, v) in tree_edges:
            on_tree += 1
        d_next = poincare_distance(coords[v], target_pos)
        margin = min(margin, d_prev - d_next)
        d_prev = d_next
    return on_tree / (len(path) - 1), margin


def main() -> None:
    rows = []
    for gname, build in {
        "ba8k": lambda s: nx.barabasi_albert_graph(8000, 2, seed=s),
        "hk8k": lambda s: nx.powerlaw_cluster_graph(8000, 2, 0.3, seed=s),
    }.items():
        for gseed in GRAPH_SEEDS:
            sub = from_networkx(build(gseed))
            radj = reverse_adjacency(sub.adj)
            root = _approx_center(sub.adj)
            children, parent, order = _bfs_tree(sub.adj, root)
            tree_edges = set()
            for v in order[1:]:
                tree_edges.add((parent[v], v))
                tree_edges.add((v, parent[v]))
            depth = {root: 0}
            for v in order[1:]:
                depth[v] = depth[parent[v]] + 1
            max_depth = max(depth.values())

            t0 = time.perf_counter()
            c64 = sarkar_nd_coords(sub.adj, dim=3, seed=42)
            c32_round = round_f32(c64)
            c32_rebuilt = round_f32(
                sarkar_nd_coords(sub.adj, tau=14.0 / max_depth, dim=3, seed=42)
            )
            print(
                f"{gname} seed {gseed}: depth {max_depth}, "
                f"embeddings {time.perf_counter() - t0:.1f}s"
            )

            rng = random.Random(42)
            nodes = list(sub.adj)
            uniform = [tuple(rng.sample(nodes, 2)) for _ in range(N_QUERIES)]

            strata = {"uniform": uniform}
            if gseed == 42:
                degs = {v: len(sub.adj[v]) for v in nodes}
                cut = sorted(degs.values())[int(0.99 * len(nodes))]
                hubs = [v for v in nodes if degs[v] >= cut]
                min_deg = min(degs.values())
                leaves = [v for v in nodes if degs[v] == min_deg]
                srng = random.Random(7)
                for sname, a, b in (
                    ("hub-hub", hubs, hubs),
                    ("hub-leaf", hubs, leaves),
                    ("leaf-hub", leaves, hubs),
                    ("leaf-leaf", leaves, leaves),
                ):
                    strata[sname] = [
                        (srng.choice(a), srng.choice(b)) for _ in range(N_STRATUM)
                    ]
                    strata[sname] = [(s, t) for s, t in strata[sname] if s != t]

            for stratum, queries in strata.items():
                optimal = {}
                for q in queries:
                    optimal[q] = dijkstra(sub.adj, *q).cost

                variants = {
                    "greedy-f64": (c64, None),
                    "bi-f64": (c64, radj),
                    "greedy-f32round": (c32_round, None),
                    "greedy-f32rebuilt": (c32_rebuilt, None),
                }
                for vname, (coords, ra) in variants.items():
                    for q in queries:
                        if ra is None:
                            r = greedy(
                                sub.adj, coords, *q, score=hyperbolic_distance_score
                            )
                        else:
                            r = greedy_bidirectional(
                                sub.adj, coords, *q,
                                score=hyperbolic_distance_score, radj=ra,
                            )
                        tree_frac = margin = None
                        if vname == "greedy-f64" and r.success:
                            tree_frac, margin = path_diagnostics(
                                r.path, c64, tree_edges
                            )
                        rows.append(
                            {
                                "graph": gname,
                                "gseed": gseed,
                                "stratum": stratum,
                                "variant": vname,
                                "source": q[0],
                                "target": q[1],
                                "success": r.success,
                                "nodes_explored": r.nodes_explored,
                                "stretch": r.cost / optimal[q] if r.success else None,
                                "tree_frac": tree_frac,
                                "margin": margin,
                            }
                        )

    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "phase6a_diagnostics.csv"
    df.to_csv(out, index=False)

    print("\n=== replication across graph seeds (uniform queries) ===")
    uni = df[df["stratum"] == "uniform"]
    for (gname, vname), part in uni.groupby(["graph", "variant"], sort=False):
        per_seed = part.groupby("gseed")["success"].mean()
        print(
            f"{gname} {vname:<17} success mean {part['success'].mean():.3f} "
            f"min {per_seed.min():.3f} max {per_seed.max():.3f}  "
            f"stretch {part[part['success']]['stretch'].mean():.2f}"
        )

    print("\n=== strata (seed-42 instances, greedy-f64 / bi-f64) ===")
    st = df[(df["stratum"] != "uniform") & df["variant"].isin(["greedy-f64", "bi-f64"])]
    for (gname, stratum, vname), part in st.groupby(
        ["graph", "stratum", "variant"], sort=False
    ):
        ok = part[part["success"]]
        print(
            f"{gname} {stratum:<9} {vname:<10} success {part['success'].mean():.3f}  "
            f"stretch {ok['stretch'].mean():.2f}"
        )

    print("\n=== tree usage and monotonicity margin (greedy-f64, all instances) ===")
    diag = df[(df["variant"] == "greedy-f64") & df["success"]].dropna(
        subset=["tree_frac"]
    )
    for gname, part in diag.groupby("graph", sort=False):
        print(
            f"{gname}: tree-step fraction mean {part['tree_frac'].mean():.3f} "
            f"(p10 {part['tree_frac'].quantile(0.1):.3f}, "
            f"p90 {part['tree_frac'].quantile(0.9):.3f}); "
            f"margin p1 {part['margin'].quantile(0.01):.2e}, "
            f"median {part['margin'].median():.3f}"
        )

    print(f"\nraw results written to {out}")


if __name__ == "__main__":
    main()
