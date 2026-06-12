"""Phase 5b: the two-pass 3D clock on Athens - does the dial channel enhance greedy?

User spec: xz carries the physical map (x east, z north), xy carries the
distance dial as step slopes, pass 2 places (x, y, z) to accommodate both.
The slope formulation makes the dial reversal-consistent (tan has period
180 deg), so unlike the 2D dial this one is geometrically well-posed:
exact on trees, least squares across cycles.

The decisive ablation is against the same router on plain 2D true
coordinates (the x/z channels alone): any difference is the causal
contribution of the dial channel. Two dial scalings - the native
least-squares fit (c3d-raw) and the Phase 3c 50/50 channel balance
(c3d-bal) - plus bidirectional on everything (Phase 5 default protocol).

Same 300 seed-42 queries as Phases 3/4b/5. McNemar exact tests inline.

Results: results/phase5b_clock3d.csv

Run: uv run python experiments/phase5b_clock3d.py
"""

import random
import time
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest

from compass.embedding import clock3d_coords
from compass.graph import from_osm_graphml
from compass.routing import (
    angle_score,
    dijkstra,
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

    t0 = time.perf_counter()
    embeddings = {
        "true2d": sub.coords,
        "c3d-raw": clock3d_coords(sub.adj, sub.coords),
        "c3d-bal": clock3d_coords(sub.adj, sub.coords, dial_weight=1.0),
    }
    print(f"embeddings: {time.perf_counter() - t0:.2f}s")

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
        run(
            f"greedy/{ename}",
            lambda s, t, c=coords: greedy(sub.adj, c, s, t, score=angle_score),
        )
        run(
            f"bi/{ename}",
            lambda s, t, c=coords: greedy_bidirectional(
                sub.adj, c, s, t, score=angle_score, radj=radj
            ),
        )

    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "phase5b_clock3d.csv"
    df.to_csv(out, index=False)

    print(f"\nathens_center, {len(sub.adj)} nodes, {N_QUERIES} queries, seed {SEED}\n")
    header = f"{'algorithm':<16} {'success':>8} {'explored':>9} {'stretch':>8} {'ms':>7}"
    print(header)
    print("-" * len(header))
    for name in df["algorithm"].unique():
        p = df[df["algorithm"] == name]
        ok = p[p["success"]]
        print(
            f"{name:<16} {p['success'].mean():>7.1%} {p['nodes_explored'].mean():>9.0f} "
            f"{ok['stretch'].mean():>8.2f} {p['ms'].mean():>7.1f}"
        )

    print("\nMcNemar exact: dial channel vs plain 2D true (same queries, paired)")
    for proto in ("greedy", "bi"):
        base = df[df["algorithm"] == f"{proto}/true2d"].set_index(["source", "target"])
        for ename in ("c3d-raw", "c3d-bal"):
            var = df[df["algorithm"] == f"{proto}/{ename}"].set_index(["source", "target"])
            j = base[["success"]].join(var[["success"]], lsuffix="_base", rsuffix="_var")
            b = int(((~j["success_base"]) & j["success_var"]).sum())
            c = int((j["success_base"] & (~j["success_var"])).sum())
            verdict = "n/a" if b + c == 0 else f"p={binomtest(b, b + c, 0.5).pvalue:.2e}"
            print(f"  {proto}/{ename:<8} vs {proto}/true2d: gained={b:>3} lost={c:>3}  {verdict}")

    print(f"\nraw results written to {out}")


if __name__ == "__main__":
    main()
