"""Phase 6h: positive control for 6g, and the fair float64 test of Blasius.

Phase 6g reported Blasius et al.'s 2D adaptive embedding built in float64
at 82% greedy on as-caida. Before that number can carry any claim it
needs a positive control (does *our* re-implementation reproduce their
published 100% when built at high precision?), and a representation
check: the exact embedding reaches hyperbolic radius ~54, but a float64
Poincare-disk point cannot exceed ~37.4 (|z| <= 1 - 2^-53), and 6g's rim
clamp cut at ~28. Blasius store native polar (r, theta) doubles, which
hold r = 54 fine. So 6g may have measured the disk, not the method.

Embeddings (same CAIDA graph, same BFS tree, same 300 queries as 6d-6g):

  exact-hp        disk Mobius build at 1000 bits (~ their 300-digit MPFR),
                  routed at 1000 bits. Theory (their Thm 3.1): strict
                  greedy 100%. Anything less = our re-implementation is
                  wrong.
  disk{P}->f64    disk build at P bits, polar coords rounded to doubles,
                  routed in float64 (stable polar cosh-distance). P = 1000
                  is their published protocol: target 100% / 1.098.
                  Lower P = construction-precision sweep.
  polar-f64       their construction done natively in float64 polar
                  coordinates with cancellation-free formulas - Blasius's
                  method with no extended precision anywhere, in the
                  representation they themselves use. THE fair 6g.
  blasius2d-disk  6g's float64 Poincare-disk build (for pairing).
  s3d-ada         our 3D adaptive Sarkar, float64 Poincare ball (6e).

Routers: strict (textbook memoryless greedy: strictly closer or fail),
greedy (project default, visited set), bi (bidirectional).

Results: results/phase6h_blasius_control.csv
Run: uv run python experiments/phase6h_blasius_control.py
"""

import random
import time
from pathlib import Path

import mpmath as mp
import numpy as np
import pandas as pd
from phase6d_caida import DATA, load_caida  # sibling experiment module
from phase6g_blasius_float64 import blasius_2d_adaptive
from scipy.stats import binomtest

from compass.embedding import sarkar_nd_coords
from compass.embedding.blasius import (
    FLOAT64,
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
SEED = 42
N_QUERIES = 300
N_FRESH = 2_000
FRESH_SEED = 43
HP = 1000  # bits; 300 decimal digits ~ 997 bits
SWEEP = [53, 64, 80, 96, 128, 160, 256, HP]


def run_queries(adj, radj, embeddings, queries, gname, optimal, protos=("strict", "greedy", "bi")):
    """embeddings: name -> (coords, score, dist, prec or None)."""
    rows = []
    for ename, (coords, score, dist, prec) in embeddings.items():
        ctx = mp.workprec(prec) if prec else _null()
        with ctx:
            for proto in protos:
                if proto == "bi" and prec:
                    continue  # bi at 1000 bits adds nothing to the control
                t0 = time.perf_counter()
                for s, t in queries:
                    if proto == "strict":
                        r = greedy_strict(adj, coords, s, t, dist)
                    elif proto == "greedy":
                        r = greedy(adj, coords, s, t, score=score)
                    else:
                        r = greedy_bidirectional(adj, coords, s, t, score=score, radj=radj)
                    rows.append(
                        {
                            "graph": gname,
                            "algorithm": f"{proto}/{ename}",
                            "source": s,
                            "target": t,
                            "success": r.success,
                            "nodes_explored": r.nodes_explored,
                            "stretch": r.cost / optimal[(s, t)] if r.success else None,
                        }
                    )
                print(f"  routed {proto}/{ename} in {time.perf_counter() - t0:.0f}s")
    return rows


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def summarize(df, label):
    print(f"\n{label}")
    header = f"{'algorithm':<26} {'success':>8} {'explored':>9} {'stretch':>8}"
    print(header)
    print("-" * len(header))
    for name in df["algorithm"].unique():
        p = df[df["algorithm"] == name]
        ok = p[p["success"]]
        stretch = ok["stretch"].mean() if len(ok) else float("nan")
        print(
            f"{name:<26} {p['success'].mean():>7.1%} "
            f"{p['nodes_explored'].mean():>9.1f} {stretch:>8.3f}"
        )


def mcnemar(df, a_name, b_name):
    a = df[df["algorithm"] == a_name].set_index(["source", "target"])
    b = df[df["algorithm"] == b_name].set_index(["source", "target"])
    j = a[["success"]].join(b[["success"]], lsuffix="_a", rsuffix="_b")
    w = int((j["success_a"] & ~j["success_b"]).sum())
    lo = int((~j["success_a"] & j["success_b"]).sum())
    p = binomtest(w, w + lo, 0.5).pvalue if w + lo else float("nan")
    print(f"  {a_name:<24} vs {b_name:<24} wins={w:>3} losses={lo:>3}  p={p:.2e}")


def displacement(f64: dict, exact: dict) -> np.ndarray:
    """Hyperbolic distance of each float64 node from its exact position."""
    out = []
    with mp.workprec(200):
        for v, (r, t) in exact.items():
            a = (mp.mpf(f64[v][0]), mp.mpf(f64[v][1]))
            c = polar_cosh_distance_mp(a, (r, t))
            out.append(float(mp.acosh(max(c, mp.mpf(1)))))
    return np.array(out)


def main() -> None:
    sub = load_caida(DATA)
    adj = sub.adj
    radj = reverse_adjacency(adj)
    tree = spanning_tree(adj)
    print(
        f"as-caida: {len(adj)} nodes, BFS depth {tree.depth}, max tree-degree {tree.max_fanout}"
    )

    # --- constructions
    t0 = time.perf_counter()
    exact, _ = blasius_disk_mp(adj, HP, tree)
    print(f"exact build ({HP} bits): {time.perf_counter() - t0:.0f}s")
    with mp.workprec(HP):
        rmax = max(r for r, _ in exact.values())
    print(f"exact max radius {float(rmax):.2f} (float64 disk cap ~37.4)")

    sweep = {}
    diag = []
    for P in SWEEP:
        t0 = time.perf_counter()
        polar, clamped = (exact, 0) if P == HP else blasius_disk_mp(adj, P, tree)
        f64 = to_float64(polar)
        disp = displacement(f64, exact)
        sweep[P] = f64
        diag.append(("disk", P, clamped, disp))
        print(
            f"  disk {P:>4} bits: {time.perf_counter() - t0:5.0f}s  clamped {clamped:>5}  "
            f"displacement median {np.median(disp):.2e} max {disp.max():.2e}"
        )

    polar_f64 = blasius_polar(adj, FLOAT64, tree)
    disp = displacement(polar_f64, exact)
    diag.append(("polar-f64", 53, 0, disp))
    print(
        f"  polar float64: displacement median {np.median(disp):.2e} max {disp.max():.2e}  "
        f"(>1e-3: {(disp > 1e-3).sum()}, >0.1: {(disp > 0.1).sum()})"
    )

    disk_f64 = blasius_2d_adaptive(adj)
    t0 = time.perf_counter()
    s3d = sarkar_nd_coords(adj, dim=3, seed=SEED, adaptive=True)
    print(f"s3d-ada build: {time.perf_counter() - t0:.0f}s")

    def pdist(a, b):
        return poincare_distance(a, b)

    f64_polar = (polar_score, polar_cosh_distance, None)
    embeddings = {f"disk{P}->f64": (sweep[P], *f64_polar) for P in SWEEP}
    embeddings["polar-f64"] = (polar_f64, *f64_polar)
    embeddings["blasius2d-disk"] = (disk_f64, hyperbolic_distance_score, pdist, None)
    embeddings["s3d-ada"] = (s3d, hyperbolic_distance_score, pdist, None)

    # --- queries
    nodes = list(adj)
    rng = random.Random(SEED)
    queries = [tuple(rng.sample(nodes, 2)) for _ in range(N_QUERIES)]
    optimal = {q: dijkstra(adj, *q).cost for q in queries}

    rows = run_queries(
        adj,
        radj,
        {"exact-hp": (exact, polar_score_mp, polar_cosh_distance_mp, HP)},
        queries,
        "caida",
        optimal,
        protos=("strict", "greedy"),
    )
    rows += run_queries(adj, radj, embeddings, queries, "caida", optimal)
    df = pd.DataFrame(rows)

    # fresh confirmation for the two rows the claim rests on
    frng = random.Random(FRESH_SEED)
    fresh = [tuple(frng.sample(nodes, 2)) for _ in range(N_FRESH)]
    fopt = {q: dijkstra(adj, *q).cost for q in fresh}
    fsel = {k: embeddings[k] for k in (f"disk{HP}->f64", "polar-f64")}
    fdf = pd.DataFrame(run_queries(adj, radj, fsel, fresh, "caida-fresh", fopt))

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "phase6h_blasius_control.csv"
    pd.concat([df, fdf]).to_csv(out, index=False)
    ddf = pd.DataFrame(
        [
            {
                "construction": k,
                "bits": P,
                "clamped": c,
                "disp_median": float(np.median(d)),
                "disp_p99": float(np.quantile(d, 0.99)),
                "disp_max": float(d.max()),
                "n_disp_gt_1e-3": int((d > 1e-3).sum()),
            }
            for k, P, c, d in diag
        ]
    )
    ddf.to_csv(RESULTS_DIR / "phase6h_blasius_displacement.csv", index=False)

    summarize(df, f"as-caida, {N_QUERIES} queries, seed {SEED}")
    summarize(fdf, f"fresh confirmation, {N_FRESH} queries, seed {FRESH_SEED}")
    print("\nreference (Blasius et al. JEA 2020 Table 1, as-caida): MPFR 100%/1.074;")
    print("  double-rounded 100%/1.098")

    print("\nMcNemar exact (paired, 300 queries)")
    for proto in ("strict", "greedy", "bi"):
        mcnemar(df, f"{proto}/s3d-ada", f"{proto}/polar-f64")
        mcnemar(df, f"{proto}/polar-f64", f"{proto}/blasius2d-disk")
        mcnemar(df, f"{proto}/disk{HP}->f64", f"{proto}/polar-f64")
    print(f"\nraw results written to {out}")


if __name__ == "__main__":
    main()
