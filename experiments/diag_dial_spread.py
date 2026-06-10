"""Diagnostic: how spread out are dial angles on a real road network?

If most edges are short relative to y (the longest edge), their dial
readings cluster near 0 deg, every unit step points near 12 o'clock, and
clock-dial coordinates collapse toward a line. Quantifies that.

Run: uv run python experiments/diag_dial_spread.py
"""

from pathlib import Path

import numpy as np

from compass.embedding import clock_dial_coords
from compass.graph import from_osm_graphml

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    sub = from_osm_graphml(ROOT / "data" / "athens_center.graphml")
    lengths = np.array([w for nbrs in sub.adj.values() for w in nbrs.values()])
    y = lengths.max()
    dial = 180.0 * lengths / y
    print(f"edges: {len(lengths)},  y (longest edge): {y:.0f} m")
    print(f"edge length percentiles (m): "
          f"{np.percentile(lengths, [25, 50, 75, 95, 99]).round(0)}")
    print(f"dial angle percentiles (deg): "
          f"{np.percentile(dial, [25, 50, 75, 95, 99]).round(1)}")

    pos = np.stack(list(clock_dial_coords(sub.adj, seed=0).values()))
    centered = pos - pos.mean(axis=0)
    _, s, _ = np.linalg.svd(centered, full_matrices=False)
    print(f"embedding extent: x {np.ptp(pos[:, 0]):.0f} units, y {np.ptp(pos[:, 1]):.0f} units")
    print(f"principal-axis spread ratio: {s[0] / s[1]:.1f} : 1")


if __name__ == "__main__":
    main()
