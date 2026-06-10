"""Greedy local directional routing.

At each step the packet looks only at the current node's neighbors and
forwards to the one with the best (lowest) score toward the destination.
A visited set prevents oscillation: already-visited nodes are never
re-entered, and the route *fails* when no unvisited neighbor remains.
It never retreats -- retreating is what the backtracking variant adds --
so the visited set is termination bookkeeping, not search.

Scoring is pluggable so the same router covers angle-only (Phase 1),
distance-only, and blended alpha/beta variants (Phase 4) over any geometry.
A score function maps (current_pos, neighbor_pos, target_pos) -> float,
lower is better.
"""

from collections.abc import Callable

import numpy as np

from compass.geometry.euclidean import angle_diff, bearing, distance
from compass.routing import RouteResult

ScoreFn = Callable[[np.ndarray, np.ndarray, np.ndarray], float]


def angle_score(current: np.ndarray, neighbor: np.ndarray, target: np.ndarray) -> float:
    """Deviation between the bearing to the neighbor and the bearing to the target."""
    return angle_diff(bearing(current, neighbor), bearing(current, target))


def distance_score(current: np.ndarray, neighbor: np.ndarray, target: np.ndarray) -> float:
    """Remaining distance from the neighbor to the target (classic greedy geographic)."""
    return distance(neighbor, target)


def blended_score(alpha: float, beta: float) -> ScoreFn:
    """score = alpha * distance_to_target + beta * angular_error (notes, Phase 4)."""

    def score(current: np.ndarray, neighbor: np.ndarray, target: np.ndarray) -> float:
        return alpha * distance_score(current, neighbor, target) + beta * angle_score(
            current, neighbor, target
        )

    return score


def greedy(
    adj: dict,
    coords: dict,
    source,
    target,
    score: ScoreFn = angle_score,
) -> RouteResult:
    if source == target:
        return RouteResult(path=[source], cost=0.0, nodes_explored=1, success=True)

    target_pos = coords[target]
    path = [source]
    visited = {source}
    cost = 0.0
    current = source

    while current != target:
        current_pos = coords[current]
        candidates = [v for v in adj[current] if v not in visited]
        if not candidates:
            # local minimum / dead end: pure greedy gives up rather than retreating
            return RouteResult(path=path, cost=cost, nodes_explored=len(path), success=False)
        best = min(candidates, key=lambda v: score(current_pos, coords[v], target_pos))
        cost += adj[current][best]
        path.append(best)
        visited.add(best)
        current = best

    return RouteResult(path=path, cost=cost, nodes_explored=len(path), success=True)
