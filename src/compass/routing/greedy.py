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

from compass.geometry.euclidean import distance
from compass.geometry.hyperbolic import poincare_distance
from compass.routing import RouteResult

ScoreFn = Callable[[np.ndarray, np.ndarray, np.ndarray], float]


def angle_score(current: np.ndarray, neighbor: np.ndarray, target: np.ndarray) -> float:
    """Angle in [0, pi] between the step direction and the direction to the target.

    Dimension-agnostic: in 2D this is exactly the bearing difference; in
    stacked/higher-dimensional coordinates it is the angle between the
    difference vectors. Degenerate (zero-length) directions score 0.
    """
    u = neighbor - current
    v = target - current
    norm = float(np.linalg.norm(u)) * float(np.linalg.norm(v))
    if norm == 0.0:
        return 0.0
    return float(np.arccos(np.clip(float(np.dot(u, v)) / norm, -1.0, 1.0)))


def distance_score(current: np.ndarray, neighbor: np.ndarray, target: np.ndarray) -> float:
    """Remaining distance from the neighbor to the target (classic greedy geographic)."""
    return distance(neighbor, target)


def hyperbolic_distance_score(
    current: np.ndarray, neighbor: np.ndarray, target: np.ndarray
) -> float:
    """Remaining hyperbolic distance to the target (Poincare-disk coordinates).

    The standard consumer for hyperbolic embeddings: on a Sarkar tree
    embedding, greedy under this score makes monotone progress
    (Kleinberg 2007), so delivery on the tree is guaranteed.
    """
    return poincare_distance(neighbor, target)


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
