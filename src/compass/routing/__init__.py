"""Routing algorithms over the shared adjacency-dict substrate.

Modules:

- ``dijkstra``  -- baseline; correctness checked against networkx as oracle
- ``astar``     -- coordinate-heuristic A*
- ``greedy``    -- local directional routing with pluggable scoring
- ``backtrack`` -- greedy routing with packet memory and backtracking
- ``bidirectional`` -- two greedy walkers (source->target, target->source) meeting

Every router returns a :class:`RouteResult`, so :mod:`compass.metrics`
can compare algorithms uniformly.
"""

from dataclasses import dataclass


@dataclass
class RouteResult:
    """Outcome of a single routing query.

    ``nodes_explored`` is the primary efficiency metric: the number of nodes
    the algorithm settled/visited while searching, independent of
    implementation speed.
    """

    path: list | None
    cost: float
    nodes_explored: int
    success: bool
    backtracks: int = 0


from compass.routing.astar import astar  # noqa: E402
from compass.routing.backtrack import greedy_backtrack  # noqa: E402
from compass.routing.bidirectional import greedy_bidirectional, reverse_adjacency  # noqa: E402
from compass.routing.clock import approx_diameter, clock_score, coords_diameter  # noqa: E402
from compass.routing.dijkstra import dijkstra, single_source_distances  # noqa: E402
from compass.routing.greedy import (  # noqa: E402
    angle_score,
    blended_score,
    distance_score,
    greedy,
    greedy_strict,
    hyperbolic_compass_score,
    hyperbolic_distance_score,
)

__all__ = [
    "RouteResult",
    "angle_score",
    "approx_diameter",
    "astar",
    "blended_score",
    "clock_score",
    "coords_diameter",
    "distance_score",
    "dijkstra",
    "greedy",
    "greedy_backtrack",
    "greedy_bidirectional",
    "greedy_strict",
    "hyperbolic_compass_score",
    "hyperbolic_distance_score",
    "reverse_adjacency",
    "single_source_distances",
]
