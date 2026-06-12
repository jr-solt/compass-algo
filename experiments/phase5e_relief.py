"""Phase 5e: compass greedy on the curvature-relief 3D embedding of Athens.

User spec: keep the geographic map as the flat plane, lift winding roads
out of it so embedded edge lengths equal true road lengths (1 m of excess
road = 1 m of y displacement). Unlike the closed clock program, this puts
distance on a *length* channel (symmetric, well-posed) and the solved
relief aggregates curvature globally - information the router cannot read
from its own incident edges.

Expectation recorded in advance - uncertain, reasons both ways: the
relief makes straight-line geometry honest about travel cost (for), but
Athens greedy failures are mostly one-way-street traps, which no
distance-honesty can fix, and any displacement off the flat map distorts
the angles compass consumes (against; this is what sank the dial).

Flat 2D true coordinates are the exact ablation control. Both score
rules (compass/angle and distance), both protocols (greedy and
bidirectional), same 300 seed-42 queries. McNemar exact inline.

Results: results/phase5e_relief.csv

Run: uv run python experiments/phase5e_relief.py
"""

import random
import time
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest

from compass.embedding import relief_coords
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

    t0 = time.perf_counter()
    relief = relief_coords(sub.adj, sub.coords)
    print(f"relief solve: {time.perf_counter() - t0:.2f}s")
    lift = pd.Series({v: relief[v][1] for v in sub.adj})
    print(f"relief spread: std {lift.std():.0f} m, max |y| {lift.abs().max():.0f} m")

    embeddings = {"true2d": sub.coords, "relief": relief}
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
    out = RESULTS_DIR / "phase5e_relief.csv"
    df.to_csv(out, index=False)

    print(f"\nathens_center, {len(sub.adj)} nodes, {N_QUERIES} queries, seed {SEED}\n")
    header = f"{'algorithm':<18} {'success':>8} {'explored':>9} {'stretch':>8} {'ms':>7}"
    print(header)
    print("-" * len(header))
    for name in df["algorithm"].unique():
        p = df[df["algorithm"] == name]
        ok = p[p["success"]]
        print(
            f"{name:<18} {p['success'].mean():>7.1%} {p['nodes_explored'].mean():>9.0f} "
            f"{ok['stretch'].mean():>8.2f} {p['ms'].mean():>7.1f}"
        )

    print("\nMcNemar exact: relief vs flat true2d (paired, same queries)")
    for proto in ("greedy", "bi"):
        for sname in ("ang", "dist"):
            a = df[df["algorithm"] == f"{proto}-{sname}/relief"].set_index(["source", "target"])
            b = df[df["algorithm"] == f"{proto}-{sname}/true2d"].set_index(["source", "target"])
            j = a[["success"]].join(b[["success"]], lsuffix="_r", rsuffix="_t")
            wins = int((j["success_r"] & (~j["success_t"])).sum())
            losses = int(((~j["success_r"]) & j["success_t"]).sum())
            verdict = "n/a" if wins + losses == 0 else (
                f"p={binomtest(wins, wins + losses, 0.5).pvalue:.2e}"
            )
            print(f"  {proto}-{sname}: relief wins={wins:>3} losses={losses:>3}  {verdict}")

    print(f"\nraw results written to {out}")


if __name__ == "__main__":
    main()
