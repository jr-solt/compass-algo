"""Phase 6g: Blasius et al.'s 2D adaptive embedding, built in float64.

The user's question, stated exactly: run the Blasius/Friedrich/Katzmann/
Krohmer (JEA 2020) experiment "exactly as they did with float64
navigation, but instead of the MPFR construction also use float64."

Their experiment (Table 1, as-caida20071105): embed the BFS spanning tree
in the *2D* hyperbolic plane with **degree-adaptive ideal-polygon edge
lengths** (each node fans its children out at equal angles in an ideal
polygon sized for its tree-degree; the edge to a node gets length
2*max(ell(parent), ell(child))), then route greedily. They build the
coordinates with 300-digit MPFR and report guaranteed 100% / stretch
1.074; rounding those coordinates to doubles gives 100% / 1.098. They
call the MPFR requirement "rather unsatisfying."

This script runs that *same* construction with no extended precision at
all -- float64 from the first Mobius step to the last, the same arithmetic
the navigation already uses. It is the missing cell of the project's grid:
Phase 6d ran 2D with a *fixed* tau (19.7% greedy) and Phase 6e ran the
adaptive lengths only in 3D/5D. Here is their exact 2D adaptive embedding,
the one their Table 1 reports, with the MPFR swapped for a double.

Faithfulness note: children are placed at *exactly* equal angles via the
2D complex-arithmetic layout (compass.embedding.sarkar._place), i.e. the
true ideal-polygon placement -- not the d-dimensional repulsion sphere
code, which only approximates equal angles and would also choke on
CAIDA's fan-out-2,181 hub (O(k^2) per node). In exact 2D the measured
sphere-code angle equals 2*pi/k, so the adaptive radius reduces to
_ideal_polygon_radius(k) on the node's tree-degree k -- their formula.

Results: results/phase6g_blasius_float64.csv

Run: uv run python experiments/phase6g_blasius_float64.py
"""

import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
from phase6d_caida import DATA, load_caida  # sibling experiment module
from scipy.stats import binomtest

import cmath
import math

from compass.embedding.sarkar import (
    _approx_center,
    _bfs_tree,
    _ideal_polygon_radius,
    sarkar_coords,
)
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
N_FRESH = 2_000
FRESH_SEED = 43


def blasius_2d_adaptive(adj: dict) -> dict[int, np.ndarray]:
    """Blasius et al.'s 2D adaptive ideal-polygon embedding, in float64.

    Exact equal-angle placement (the 2D ideal polygon). Each tree node of
    tree-degree k gets radius ell(k) = ideal-polygon center-to-side
    distance of the k-gon (k < 2 -> 0, a leaf imposes no separation); the
    edge parent(v) -> v has hyperbolic length 2*max(ell(parent), ell(v)),
    so hubs get long edges and leaves short ones. Root at the approximate
    graph center, matching every other Sarkar embedding in the project.
    """
    root = _approx_center(adj)
    children, parent, order = _bfs_tree(adj, root)
    tdeg = {v: len(children[v]) + (0 if parent[v] is None else 1) for v in order}

    cache: dict[int, float] = {}

    def ell(v) -> float:
        k = tdeg[v]
        if k < 2:
            return 0.0
        if k not in cache:
            cache[k] = _ideal_polygon_radius(k)
        return cache[k]

    def tau_of(c) -> float:
        return 2.0 * max(ell(parent[c]), ell(c))

    # Exact equal-angle 2D layout (the ideal polygon), mirroring
    # compass.embedding.sarkar._place, but with the SAME float64 rim clamp
    # the 3D/5D construction uses (max_norm = 1 - 1e-12). This is the
    # honest float64 reality: adaptive lengths on a fan-out-2,181 hub push
    # points onto the representable rim, where MPFR keeps resolving and a
    # double cannot. Without the clamp the unclamped _place divides by zero
    # (1 - conj(z)*z_parent collapses to 0) -- that division-by-zero *is*
    # the precision wall this experiment is meant to measure.
    max_norm = 1.0 - 1e-12
    pos: dict = {root: 0j}
    for u in order:
        kids = children[u]
        if not kids:
            continue
        z = pos[u]
        if u == root:
            slots = len(kids)
            phi = 0.0
            offset = 0
        else:
            slots = len(kids) + 1  # parent direction takes one slot
            w_parent = (pos[parent[u]] - z) / (1 - z.conjugate() * pos[parent[u]])
            phi = cmath.phase(w_parent)
            offset = 1
        for k, c in enumerate(kids):
            step = math.tanh(tau_of(c) / 2.0)
            w = step * cmath.exp(1j * (phi + 2.0 * math.pi * (k + offset) / slots))
            p = (w + z) / (1 + z.conjugate() * w)
            if abs(p) >= max_norm:
                p = p * (max_norm / abs(p))
            pos[c] = p
    return {n: np.array([p.real, p.imag]) for n, p in pos.items()}


def max_radius(coords: dict) -> float:
    top = max(float(np.linalg.norm(p)) for p in coords.values())
    return 2.0 * float(np.arctanh(min(top, 1.0 - 1e-15)))


def run_queries(adj, radj, embeddings, queries, gname):
    optimal = {}
    rows = []

    def run(name, fn):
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

    run("dijkstra", lambda s, t: dijkstra(adj, s, t))
    for ename, coords in embeddings.items():
        run(
            f"greedy/{ename}",
            lambda s, t, c=coords: greedy(
                adj, c, s, t, score=hyperbolic_distance_score
            ),
        )
        run(
            f"bi/{ename}",
            lambda s, t, c=coords, ra=radj: greedy_bidirectional(
                adj, c, s, t, score=hyperbolic_distance_score, radj=ra
            ),
        )
    return rows


def summarize(df, label):
    print(f"\n{label}")
    header = f"{'algorithm':<18} {'success':>8} {'explored':>9} {'stretch':>8}"
    print(header)
    print("-" * len(header))
    for name in df["algorithm"].unique():
        p = df[df["algorithm"] == name]
        ok = p[p["success"]]
        stretch = ok["stretch"].mean() if len(ok) else float("nan")
        print(
            f"{name:<18} {p['success'].mean():>7.1%} "
            f"{p['nodes_explored'].mean():>9.0f} {stretch:>8.2f}"
        )


def main() -> None:
    sub = load_caida(DATA)
    adj = sub.adj
    radj = reverse_adjacency(adj)
    n = len(adj)
    m = sum(len(nbrs) for nbrs in adj.values()) // 2

    root = _approx_center(adj)
    children, parent, order = _bfs_tree(adj, root)
    depth = {root: 0}
    dmax = 0
    for v in order[1:]:
        depth[v] = depth[parent[v]] + 1
        dmax = max(dmax, depth[v])
    fan = max(len(children[v]) + (1 if parent[v] is not None else 0) for v in adj)
    print(f"as-caida20071105: {n} nodes, {m} edges, depth {dmax}, max fan-out {fan}")

    t0 = time.perf_counter()
    embeddings = {
        # their exact 2D construction, adaptive lengths, float64 throughout:
        "blasius2d-f64": blasius_2d_adaptive(adj),
        # within-construction reference: same 2D, *fixed* tau (Phase 6d s2d):
        "s2d-fixed": sarkar_coords(adj),
    }
    print(f"construction (float64): {time.perf_counter() - t0:.0f}s")
    for name, c in embeddings.items():
        print(f"  {name}: max radius {max_radius(c):.2f}")

    rng = random.Random(SEED)
    nodes = list(adj)
    queries = [tuple(rng.sample(nodes, 2)) for _ in range(N_QUERIES)]
    rows = run_queries(adj, radj, embeddings, queries, "caida")
    df = pd.DataFrame(rows)

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "phase6g_blasius_float64.csv"
    df.to_csv(out, index=False)

    summarize(df, f"as-caida, {n} nodes, {N_QUERIES} queries, seed {SEED}")

    print("\nreference (Blasius et al., JEA 2020, same graph, 2D adaptive embedding):")
    print("  300-digit MPFR construction:  100% / stretch 1.074 (guaranteed delivery)")
    print("  coordinates rounded to double: 100% / stretch 1.098")
    print("  -> rows above are their construction with float64 ALSO in the build.")

    # fresh-query confirmation of the headline (float64-built adaptive 2D)
    frng = random.Random(FRESH_SEED)
    fresh = [tuple(frng.sample(nodes, 2)) for _ in range(N_FRESH)]
    fresh_rows = run_queries(
        adj, radj, {"blasius2d-f64": embeddings["blasius2d-f64"]}, fresh, "caida-fresh"
    )
    fdf = pd.DataFrame(fresh_rows)
    summarize(fdf, f"fresh confirmation: {N_FRESH} queries, seed {FRESH_SEED}")

    # paired McNemar: does float64 adaptive 2D beat float64 fixed-tau 2D?
    print("\nMcNemar exact (paired, same 300 queries): blasius2d-f64 vs s2d-fixed")
    for proto in ("greedy", "bi"):
        a = df[df["algorithm"] == f"{proto}/blasius2d-f64"].set_index(
            ["source", "target"]
        )
        b = df[df["algorithm"] == f"{proto}/s2d-fixed"].set_index(["source", "target"])
        j = a[["success"]].join(b[["success"]], lsuffix="_a", rsuffix="_b")
        wins = int((j["success_a"] & ~j["success_b"]).sum())
        losses = int((~j["success_a"] & j["success_b"]).sum())
        verdict = (
            "n/a"
            if wins + losses == 0
            else f"p={binomtest(wins, wins + losses, 0.5).pvalue:.2e}"
        )
        print(f"  {proto:>6}: adaptive wins={wins:>3} losses={losses:>3}  {verdict}")

    print(f"\nraw results written to {out}")


if __name__ == "__main__":
    main()
