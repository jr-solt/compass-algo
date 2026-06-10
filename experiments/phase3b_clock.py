"""Phase 3b: clock coordinates on Athens, both readings of the clock.

Two O(V+E) one-pass BFS embeddings (see compass.embedding.clock_coords):

- ``cdial`` -- THE clock concept: edge degrees encode real-world distance
  (0 deg = zero, 180 deg = y = largest edge length). Weights only, no
  geometry; geographic direction is reserved for Phase 4 extra dimensions.
- ``cbear`` -- comparison variant: edge degrees are sensed compass
  bearings, lengths discarded.

Questions this answers:

1. Can either local-information embedding route better than landmark MDS
   (which scrambled neighborhoods and collapsed greedy to ~3%)?
2. Which clock reading carries more routing information on real roads?
3. Is direction-matching (angle score) or the distance dial the right
   consumer for each? How root-sensitive are they? (3 roots each.)

Baselines on true coordinates are rerun on the identical 300 queries so
the table is self-contained and comparable with phase3_roads.csv.

Requires data/athens_center.graphml (run experiments/fetch_data.py once).
Results: results/phase3b_clock.csv

Run: uv run python experiments/phase3b_clock.py
"""

import random
import time
from pathlib import Path

import pandas as pd

from compass.embedding import clock_bfs_coords, clock_dial_coords
from compass.graph import from_osm_graphml
from compass.routing import angle_score, dijkstra, distance_score, greedy, greedy_backtrack

ROOT = Path(__file__).resolve().parent.parent
GRAPHML = ROOT / "data" / "athens_center.graphml"
RESULTS_DIR = ROOT / "results"
SEED = 42
N_QUERIES = 300
CLOCK_ROOT_SEEDS = (0, 1, 2)


def main() -> None:
    print(f"loading {GRAPHML.name} ...")
    sub = from_osm_graphml(GRAPHML)
    n = len(sub.adj)
    print(f"largest SCC: {n} nodes, {sum(len(v) for v in sub.adj.values())} directed edges")

    coord_sets = {}
    for root_seed in CLOCK_ROOT_SEEDS:
        t0 = time.perf_counter()
        coord_sets[f"cdial-r{root_seed}"] = clock_dial_coords(sub.adj, seed=root_seed)
        coord_sets[f"cdlog-r{root_seed}"] = clock_dial_coords(sub.adj, seed=root_seed, scale="log")
        coord_sets[f"cbear-r{root_seed}"] = clock_bfs_coords(sub.adj, sub.coords, seed=root_seed)
        print(f"clock coords (dial lin/log + bearing) root seed {root_seed}: "
              f"{time.perf_counter() - t0:.2f}s preprocessing")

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
    for score_name, score in (("angle", angle_score), ("dial", distance_score)):
        run(
            f"greedy-{score_name}/true",
            lambda s, t, sc=score: greedy(sub.adj, sub.coords, s, t, score=sc),
        )
        run(
            f"backtrack-{score_name}/true",
            lambda s, t, sc=score: greedy_backtrack(sub.adj, sub.coords, s, t, score=sc),
        )
        for coords_name, coords in coord_sets.items():
            run(
                f"greedy-{score_name}/{coords_name}",
                lambda s, t, sc=score, c=coords: greedy(sub.adj, c, s, t, score=sc),
            )
            run(
                f"backtrack-{score_name}/{coords_name}",
                lambda s, t, sc=score, c=coords: greedy_backtrack(sub.adj, c, s, t, score=sc),
            )

    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "phase3b_clock.csv"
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
