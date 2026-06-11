"""Phase 4b: Sarkar hyperbolic coordinates on Athens (the symmetric check).

Phase 4 showed geometry must match topology: hyperbolic embeddings win on
scale-free graphs where Euclidean ones collapse. This runs the mirror
test - the scale-free champion on the planar road network where Euclidean
geometry is honest - to complete the 2x2 (router fixed, geometry varied,
both domains).

Expectation recorded in advance (notebook 04): it should lose to A* on
raw geometry here. Planar graphs produce deep BFS trees (depth ~ sqrt n),
which shrinks tau = 30/depth against the double-precision budget, and
tree routing detours badly on grids where many alternative paths exist.

Same 300 seed-42 queries as phase3_roads.csv, so rows are comparable.
Results: results/phase4b_athens_sarkar.csv

Run: uv run python experiments/phase4b_athens_sarkar.py
"""

import random
import time
from pathlib import Path

import pandas as pd

from compass.embedding import sarkar_coords
from compass.graph import from_osm_graphml
from compass.routing import dijkstra, greedy, greedy_backtrack, hyperbolic_distance_score

ROOT = Path(__file__).resolve().parent.parent
GRAPHML = ROOT / "data" / "athens_center.graphml"
RESULTS_DIR = ROOT / "results"
SEED = 42
N_QUERIES = 300


def main() -> None:
    print(f"loading {GRAPHML.name} ...")
    sub = from_osm_graphml(GRAPHML)
    n = len(sub.adj)
    print(f"largest SCC: {n} nodes")

    t0 = time.perf_counter()
    coords = sarkar_coords(sub.adj)
    print(f"sarkar: {time.perf_counter() - t0:.2f}s preprocessing")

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
                    "backtracks": r.backtracks,
                    "ms": ms,
                }
            )

    run("dijkstra", lambda s, t: dijkstra(sub.adj, s, t))
    run(
        "greedy/sarkar",
        lambda s, t: greedy(sub.adj, coords, s, t, score=hyperbolic_distance_score),
    )
    run(
        "backtrack/sarkar",
        lambda s, t: greedy_backtrack(sub.adj, coords, s, t, score=hyperbolic_distance_score),
    )

    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "phase4b_athens_sarkar.csv"
    df.to_csv(out, index=False)

    print(f"\nathens_center, {n} nodes, {N_QUERIES} queries, seed {SEED}\n")
    header = (
        f"{'algorithm':<22} {'success':>8} {'explored':>9} {'stretch':>8} "
        f"{'backtracks':>11} {'ms':>7}"
    )
    print(header)
    print("-" * len(header))
    for name in df["algorithm"].unique():
        part = df[df["algorithm"] == name]
        ok = part[part["success"]]
        print(
            f"{name:<22} {part['success'].mean():>7.1%} {part['nodes_explored'].mean():>9.0f} "
            f"{ok['stretch'].mean():>8.2f} {part['backtracks'].mean():>11.1f} "
            f"{part['ms'].mean():>7.1f}"
        )
    print("\nphase 3 reference rows (same queries): astar/true 100% / 983 / 1.00;")
    print("greedy-angle/true 25.7% / 43 / 1.23; backtrack-angle/true 100% / 188 / 1.81")
    print(f"\nraw results written to {out}")


if __name__ == "__main__":
    main()
