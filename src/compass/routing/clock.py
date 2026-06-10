"""Clock-blended scoring: distance and direction in the same currency.

The clock face is a unit system. Remaining distance to the target is read
off a dial calibrated so 0 degrees = arrived and 180 degrees = y (the
largest distance the graph can produce); direction error is already an
angle in [0, 180] degrees. Blending the two is then degrees + degrees:

    score = alpha * dial(distance_to_target) + beta * direction_error

alpha/beta have a graph-independent meaning: how many degrees of
misalignment one dial-tick of remaining distance is worth. The corners
recover the existing scores: alpha=0 ranks like ``angle_score``, beta=0
like ``distance_score`` (the dial is a monotone rescaling, so pure
rankings are unchanged -- calibration only matters in the blend).

Dial scales:

- ``linear``: degrees proportional to distance.
- ``log``: fine resolution near the target, where decisions matter most;
  a log dial is the Euclidean preview of a hyperbolic radial coordinate.
"""

import math

import numpy as np

from compass.routing.dijkstra import single_source_distances
from compass.routing.greedy import ScoreFn, angle_score, distance


def clock_score(alpha: float, beta: float, y: float, scale: str = "linear") -> ScoreFn:
    """Build a blended score; ``y`` is the distance shown at 6 o'clock."""
    if scale not in ("linear", "log"):
        raise ValueError(f"unknown dial scale: {scale!r}")

    def dial(d: float) -> float:
        frac = d / y if scale == "linear" else math.log1p(d) / math.log1p(y)
        return 180.0 * min(frac, 1.0)

    def score(current, neighbor, target) -> float:
        direction_error = math.degrees(angle_score(current, neighbor, target))
        return alpha * dial(distance(neighbor, target)) + beta * direction_error

    return score


def approx_diameter(adj: dict) -> float:
    """Double-sweep estimate of the weighted diameter (calibrates y).

    Two Dijkstra sweeps from successively farthest nodes. The result is a
    lower bound on the true diameter, never less than half of it, and
    typically exact on geometric graphs.
    """
    start = next(iter(adj))
    far = max(single_source_distances(adj, start).items(), key=lambda kv: kv[1])[0]
    dist_far = single_source_distances(adj, far)
    far2 = max(dist_far.items(), key=lambda kv: kv[1])[0]
    dist_far2 = single_source_distances(adj, far2)
    return max(max(dist_far.values()), max(dist_far2.values()))


def coords_diameter(coords: dict) -> float:
    """Largest pairwise distance in embedding space (calibrates y when the
    embedding's scale is arbitrary, as with layout-generated coordinates)."""
    pts = np.stack(list(coords.values()))
    diff = pts[:, None, :] - pts[None, :, :]
    return float(np.sqrt((diff**2).sum(axis=-1)).max())
