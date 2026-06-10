"""Phase 3: routing on a real road network (frozen Athens, ~8.5k nodes).

Questions this answers:

1. Does geometric routing survive real road topology (true projected coords)?
2. Does the Phase 2 effect (graph-distance embeddings route better) survive
   the scalable landmark-MDS approximation (k=16 and k=64)?
3. Does the log dial finally differentiate from linear now that distances
   span meters to kilometers? (Only the blend can show this: pure dial
   rankings are calibration-independent.)
4. How often does backtracking trigger on real roads?

Requires data/athens_center.graphml (run experiments/fetch_data.py once).
Results: results/phase3_roads.csv

Run: uv run python experiments/phase3_roads.py
"""

import random
import time
from pathlib import Path

import pandas as pd

from compass.embedding import landmark_mds_coords
from compass.graph import from_osm_graphml
from compass.routing import (
    approx_diameter,
    astar,
    clock_score,
    dijkstra,
    distance_score,
    greedy,
    greedy_backtrack,
)

ROOT = Path(__file__).resolve().parent.parent
GRAPHML = ROOT / "data" / "athens_center.graphml"
RESULTS_DIR = ROOT / "results"
SEED = 42
N_QUERIES = 300


def main() -> None:
    print(f"loading {GRAPHML.name} ...")
    sub = from_osm_graphml(GRAPHML)
    n = len(sub.adj)
    print(f"largest SCC: {n} nodes, {sum(len(v) for v in sub.adj.values())} directed edges")

    for k in (16, 64):
        t0 = time.perf_counter()
        coords = landmark_mds_coords(sub.adj, k=k, seed=SEED)
        print(f"landmark MDS k={k}: {time.perf_counter() - t0:.1f}s preprocessing")
        if k == 16:
            lmds16 = coords
        else:
            lmds64 = coords

    y = approx_diameter(sub.adj)
    blend_lin = clock_score(alpha=0.75, beta=0.25, y=y, scale="linear")
    blend_log = clock_score(alpha=0.75, beta=0.25, y=y, scale="log")

    rng = random.Random(SEED)
    nodes = list(sub.adj)
    queries = [tuple(rng.sample(nodes, 2)) for _ in range(N_QUERIES)]

    print(f"routing {N_QUERIES} random queries ...")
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
                    "backtracks": r.backtracks,
                    "ms": ms,
                }
            )

    run("dijkstra", lambda s, t: dijkstra(sub.adj, s, t))
    run("astar/true", lambda s, t: astar(sub.adj, sub.coords, s, t))
    for coords_name, coords in (("true", sub.coords), ("lmds16", lmds16), ("lmds64", lmds64)):
        run(
            f"greedy-dial/{coords_name}",
            lambda s, t, c=coords: greedy(sub.adj, c, s, t, score=distance_score),
        )
        run(
            f"backtrack-dial/{coords_name}",
            lambda s, t, c=coords: greedy_backtrack(sub.adj, c, s, t, score=distance_score),
        )
    run(
        "greedy-blend-lin/true",
        lambda s, t: greedy(sub.adj, sub.coords, s, t, score=blend_lin),
    )
    run(
        "greedy-blend-log/true",
        lambda s, t: greedy(sub.adj, sub.coords, s, t, score=blend_log),
    )

    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "phase3_roads.csv"
    df.to_csv(out, index=False)

    print(f"\nathens_center, {n} nodes, {N_QUERIES} queries, seed {SEED}\n")
    header = (
        f"{'algorithm':<24} {'success':>8} {'explored':>9} {'stretch':>8} "
        f"{'backtracks':>11} {'ms':>7}"
    )
    print(header)
    print("-" * len(header))
    for name in df["algorithm"].unique():
        part = df[df["algorithm"] == name]
        ok = part[part["success"]]
        print(
            f"{name:<24} {part['success'].mean():>7.1%} {part['nodes_explored'].mean():>9.0f} "
            f"{ok['stretch'].mean():>8.2f} {part['backtracks'].mean():>11.1f} "
            f"{part['ms'].mean():>7.1f}"
        )
    print(f"\nraw results written to {out}")


if __name__ == "__main__":
    main()
