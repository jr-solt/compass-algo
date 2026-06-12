"""Phase 6e: degree-adaptive edge lengths - Blasius's polygon sizing in d dims.

Phase 6d showed why their double-rounded 2D embedding works on CAIDA
while our fixed-tau 3D does not: adaptive polygon sizing gives every
edge exactly the length its endpoints' fan-outs demand. Generalized here
via the measured sphere-code angle (m_eff = 2*pi/theta_k, then their
ideal-polygon radius), so hubs get long edges and leaves short ones.

Predictions recorded in advance:

- CAIDA 3D should improve dramatically: fixed tau = 30/9 = 3.33 starves
  the fan-out-2,181 hub, which needs ~8.2; adaptive supplies it.
- max radius should *shrink* (most nodes are leaves with short edges),
  making float32 storage even safer - tested with rounded variants.
- tree4k should get *worse*: adaptive ignores the global budget, and a
  depth-115 chain of ~1.1-length edges blows far past the wall. It is a
  hub-graph optimization, not a depth fix.

Results: results/phase6e_adaptive.csv

Run: uv run python experiments/phase6e_adaptive.py
"""

import random
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from phase6d_caida import DATA, load_caida  # sibling experiment module
from scipy.stats import binomtest

from compass.embedding import sarkar_nd_coords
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
MAX_NORM_32 = 1.0 - 1e-6


def round_f32(coords: dict) -> dict:
    out = {}
    for v, p in coords.items():
        q = np.asarray(p, dtype=np.float32).astype(np.float64)
        n = float(np.linalg.norm(q))
        if n >= MAX_NORM_32:
            q = q * (MAX_NORM_32 / n)
        out[v] = q
    return out


def max_radius(coords: dict) -> float:
    top = max(float(np.linalg.norm(p)) for p in coords.values())
    return 2.0 * float(np.arctanh(top))


def main() -> None:
    subs = {
        "caida": load_caida(DATA),
        "hk32k": from_networkx(nx.powerlaw_cluster_graph(32_000, 2, 0.3, seed=SEED)),
        "tree4k": from_networkx(nx.random_labeled_tree(4_000, seed=SEED)),
    }
    rows = []
    for gname, sub in subs.items():
        radj = reverse_adjacency(sub.adj)

        t0 = time.perf_counter()
        embeddings = {}
        for dim in (3, 5):
            embeddings[f"s{dim}d-fix"] = sarkar_nd_coords(sub.adj, dim=dim, seed=SEED)
            embeddings[f"s{dim}d-ada"] = sarkar_nd_coords(
                sub.adj, dim=dim, seed=SEED, adaptive=True
            )
        if gname == "caida":
            embeddings["s3d-ada-f32"] = round_f32(embeddings["s3d-ada"])
            embeddings["s5d-ada-f32"] = round_f32(embeddings["s5d-ada"])
        radii = ", ".join(
            f"{name} r={max_radius(c):.1f}" for name, c in embeddings.items()
        )
        print(
            f"\n=== {gname}: {len(sub.adj)} nodes; "
            f"embeddings {time.perf_counter() - t0:.0f}s; {radii} ==="
        )

        rng = random.Random(SEED)
        nodes = list(sub.adj)
        queries = [tuple(rng.sample(nodes, 2)) for _ in range(N_QUERIES)]
        optimal = {}

        def run(name, fn, gname=gname, queries=queries, optimal=optimal):
            for q in queries:
                r = fn(*q)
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
        header = f"{'algorithm':<18} {'success':>8} {'explored':>9} {'stretch':>8}"
        print(header)
        print("-" * len(header))
        for name in part["algorithm"].unique():
            p = part[part["algorithm"] == name]
            ok = p[p["success"]]
            print(
                f"{name:<18} {p['success'].mean():>7.1%} "
                f"{p['nodes_explored'].mean():>9.0f} {ok['stretch'].mean():>8.2f}"
            )

    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "phase6e_adaptive.csv"
    df.to_csv(out, index=False)

    print("\nMcNemar exact: adaptive vs fixed (paired, same queries)")
    for gname in subs:
        part = df[df["graph"] == gname]
        for dim in (3, 5):
            for proto in ("greedy", "bi"):
                a = part[part["algorithm"] == f"{proto}/s{dim}d-ada"].set_index(
                    ["source", "target"]
                )
                b = part[part["algorithm"] == f"{proto}/s{dim}d-fix"].set_index(
                    ["source", "target"]
                )
                j = a[["success"]].join(b[["success"]], lsuffix="_a", rsuffix="_f")
                wins = int((j["success_a"] & (~j["success_f"])).sum())
                losses = int(((~j["success_a"]) & j["success_f"]).sum())
                verdict = "n/a" if wins + losses == 0 else (
                    f"p={binomtest(wins, wins + losses, 0.5).pvalue:.2e}"
                )
                print(
                    f"  {gname:>6} s{dim}d {proto}: adaptive wins={wins:>3} "
                    f"losses={losses:>3}  {verdict}"
                )

    print(f"\nraw results written to {out}")


if __name__ == "__main__":
    main()
