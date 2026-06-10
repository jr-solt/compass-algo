"""Diagnostic: how does clock-coordinate bearing error grow with distance?

Clock coords integrate exact local bearings with unit steps, so adjacent
pairs should be near-perfect while far pairs accumulate loop-closure
drift. This quantifies both ends to explain the Phase 3b routing gap.

Run: uv run python experiments/diag_clock_drift.py
"""

import random
from pathlib import Path

import numpy as np

from compass.embedding import clock_bfs_coords
from compass.geometry.euclidean import angle_diff, bearing, distance
from compass.graph import from_osm_graphml

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    sub = from_osm_graphml(ROOT / "data" / "athens_center.graphml")
    clock = clock_bfs_coords(sub.adj, sub.coords, seed=0)
    rng = random.Random(42)
    nodes = list(sub.adj)
    pairs = [tuple(rng.sample(nodes, 2)) for _ in range(3000)]

    errs, dists = [], []
    for u, v in pairs:
        err = angle_diff(bearing(clock[u], clock[v]), bearing(sub.coords[u], sub.coords[v]))
        errs.append(np.degrees(err))
        dists.append(distance(sub.coords[u], sub.coords[v]))
    errs, dists = np.array(errs), np.array(dists)
    bins = np.digitize(dists, np.quantile(dists, [0.25, 0.5, 0.75]))
    print("target-bearing error (deg) vs true distance quartile:")
    for b, lab in enumerate(["nearest 25%", "25-50%", "50-75%", "farthest 25%"]):
        sel = errs[bins == b]
        print(f"  {lab:>13}: median {np.median(sel):5.1f}   90th pct {np.quantile(sel, 0.9):5.1f}")
    print(f"  {'overall':>13}: median {np.median(errs):5.1f}")

    adj_errs = [
        np.degrees(angle_diff(bearing(clock[u], clock[v]), bearing(sub.coords[u], sub.coords[v])))
        for u in nodes
        for v in sub.adj[u]
        if not np.allclose(clock[u], clock[v])
    ]
    print(f"adjacent-pair bearing error: median {np.median(adj_errs):.1f} deg")


if __name__ == "__main__":
    main()
