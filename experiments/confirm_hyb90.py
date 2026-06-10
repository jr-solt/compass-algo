"""Confirmation run: does the 90/10 geo+dial hybrid really beat pure geography?

The 90/10 weight was picked by looking at the seed-42 query set, so this
tests it on 2,000 fresh queries (seed 43) across all three dial roots.
Greedy success only -- the claim under test -- with a paired McNemar
exact p-value per root.

Run: uv run python experiments/confirm_hyb90.py
"""

import random
from pathlib import Path

from scipy.stats import binomtest

from compass.embedding import clock_dial_coords, stack_coords
from compass.graph import from_osm_graphml
from compass.routing import angle_score, greedy

ROOT = Path(__file__).resolve().parent.parent
SEED = 43  # fresh: weights were chosen on seed-42 queries
N_QUERIES = 2000


def main() -> None:
    sub = from_osm_graphml(ROOT / "data" / "athens_center.graphml")
    rng = random.Random(SEED)
    nodes = list(sub.adj)
    queries = [tuple(rng.sample(nodes, 2)) for _ in range(N_QUERIES)]

    true_ok = [greedy(sub.adj, sub.coords, s, t, score=angle_score).success for s, t in queries]
    print(f"{N_QUERIES} fresh queries (seed {SEED})")
    print(f"greedy-angle/true     : {sum(true_ok) / N_QUERIES:.1%}")

    for root_seed in (0, 1, 2):
        dial = clock_dial_coords(sub.adj, seed=root_seed)
        hyb = stack_coords([sub.coords, dial], weights=[9.0, 1.0])
        hyb_ok = [greedy(sub.adj, hyb, s, t, score=angle_score).success for s, t in queries]
        wins = sum(h and not t for h, t in zip(hyb_ok, true_ok, strict=True))
        losses = sum(t and not h for h, t in zip(hyb_ok, true_ok, strict=True))
        p = binomtest(wins, wins + losses).pvalue if wins + losses else 1.0
        print(
            f"greedy-angle/hyb90-r{root_seed}: {sum(hyb_ok) / N_QUERIES:.1%}   "
            f"wins {wins} / losses {losses}   McNemar p = {p:.4f}"
        )


if __name__ == "__main__":
    main()
