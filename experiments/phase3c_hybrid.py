"""Phase 3c: 4D hybrid coordinates - geography + distance dial at 50/50.

Each node's coordinate is the stack of two normalized blocks
(compass.embedding.compose.stack_coords):

- geographic position (projected lon/lat in meters), and
- clock-dial position (unit-step BFS, degrees = real-world edge length).

Both blocks are scaled to unit RMS spread, so with equal weights the
vector-angle comparison weighs geographic direction and dial "direction"
50/50. Routing is the n-D angle score: pick the neighbor whose step
vector best aligns with the vector to the target in 4D.

Questions this answers:

1. Does the dial block add routing signal on top of raw geography, or
   dilute it? (true-2D baseline vs 50/50 hybrid)
2. Dose, not direction: does a gentler dial weight (75/25) trend better
   or worse? Does the log dial change anything in the stack?
3. Root sensitivity of the hybrid (3 roots at 50/50).

Requires data/athens_center.graphml (run experiments/fetch_data.py once).
Results: results/phase3c_hybrid.csv

Run: uv run python experiments/phase3c_hybrid.py
"""

import random
import time
from pathlib import Path

import pandas as pd

from compass.embedding import clock_dial_coords, stack_coords
from compass.graph import from_osm_graphml
from compass.routing import angle_score, dijkstra, greedy, greedy_backtrack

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

    t0 = time.perf_counter()
    coord_sets = {}
    for root_seed in (0, 1, 2):
        dial = clock_dial_coords(sub.adj, seed=root_seed)
        coord_sets[f"hyb50-r{root_seed}"] = stack_coords([sub.coords, dial])
    dial0 = clock_dial_coords(sub.adj, seed=0)
    dial0_log = clock_dial_coords(sub.adj, seed=0, scale="log")
    coord_sets["hyb50log-r0"] = stack_coords([sub.coords, dial0_log])
    coord_sets["hyb75geo-r0"] = stack_coords([sub.coords, dial0], weights=[3.0, 1.0])
    coord_sets["hyb90geo-r0"] = stack_coords([sub.coords, dial0], weights=[9.0, 1.0])
    print(f"hybrid coordinate stacks built in {time.perf_counter() - t0:.2f}s")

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
    run("greedy-angle/true", lambda s, t: greedy(sub.adj, sub.coords, s, t, score=angle_score))
    run(
        "backtrack-angle/true",
        lambda s, t: greedy_backtrack(sub.adj, sub.coords, s, t, score=angle_score),
    )
    for coords_name, coords in coord_sets.items():
        run(
            f"greedy-angle/{coords_name}",
            lambda s, t, c=coords: greedy(sub.adj, c, s, t, score=angle_score),
        )
        run(
            f"backtrack-angle/{coords_name}",
            lambda s, t, c=coords: greedy_backtrack(sub.adj, c, s, t, score=angle_score),
        )

    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "phase3c_hybrid.csv"
    df.to_csv(out, index=False)

    print(f"\nathens_center, {n} nodes, {N_QUERIES} queries, seed {SEED}\n")
    header = (
        f"{'algorithm':<28} {'success':>8} {'explored':>9} {'stretch':>8} "
        f"{'backtracks':>11} {'ms':>7}"
    )
    print(header)
    print("-" * len(header))
    for name in df["algorithm"].unique():
        part = df[df["algorithm"] == name]
        ok = part[part["success"]]
        print(
            f"{name:<28} {part['success'].mean():>7.1%} {part['nodes_explored'].mean():>9.0f} "
            f"{ok['stretch'].mean():>8.2f} {part['backtracks'].mean():>11.1f} "
            f"{part['ms'].mean():>7.1f}"
        )
    print(f"\nraw results written to {out}")


if __name__ == "__main__":
    main()
