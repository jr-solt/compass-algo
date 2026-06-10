"""Confirmation run: does the 75/25 hybrid cut backtracking exploration?

On the seed-42 tuning queries the 75/25 geo+dial stack explored 170 nodes
vs 188 for pure geography with 47 vs 76 retreats. Tests that on 2,000
fresh queries (seed 43) across all three dial roots; paired per-query
differences with a sign-test p-value.

Run: uv run python experiments/confirm_hyb75_backtrack.py
"""

import random
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from compass.embedding import clock_dial_coords, stack_coords
from compass.graph import from_osm_graphml
from compass.routing import angle_score, greedy_backtrack

ROOT = Path(__file__).resolve().parent.parent
SEED = 43
N_QUERIES = 2000


def main() -> None:
    sub = from_osm_graphml(ROOT / "data" / "athens_center.graphml")
    rng = random.Random(SEED)
    nodes = list(sub.adj)
    queries = [tuple(rng.sample(nodes, 2)) for _ in range(N_QUERIES)]

    base = [greedy_backtrack(sub.adj, sub.coords, s, t, score=angle_score) for s, t in queries]
    print(f"{N_QUERIES} fresh queries (seed {SEED})")
    print(
        f"backtrack-angle/true   : explored {np.mean([r.nodes_explored for r in base]):.0f}  "
        f"backtracks {np.mean([r.backtracks for r in base]):.1f}"
    )

    for root_seed in (0, 1, 2):
        dial = clock_dial_coords(sub.adj, seed=root_seed)
        hyb = stack_coords([sub.coords, dial], weights=[3.0, 1.0])
        res = [greedy_backtrack(sub.adj, hyb, s, t, score=angle_score) for s, t in queries]
        diffs = [
            h.nodes_explored - b.nodes_explored for h, b in zip(res, base, strict=True)
        ]
        fewer = sum(d < 0 for d in diffs)
        more = sum(d > 0 for d in diffs)
        p = binomtest(fewer, fewer + more).pvalue if fewer + more else 1.0
        print(
            f"backtrack-angle/h75-r{root_seed}: explored "
            f"{np.mean([r.nodes_explored for r in res]):.0f}  "
            f"backtracks {np.mean([r.backtracks for r in res]):.1f}   "
            f"fewer/more than true: {fewer}/{more}   sign-test p = {p:.4f}"
        )


if __name__ == "__main__":
    main()
