"""Bidirectional greedy routing: two walkers, source->target and target->source.

Two independent greedy walkers run in alternation: the forward walker
routes from the source toward the target on the graph as given; the
backward walker routes from the target toward the source on the
*reversed* adjacency, so every edge it traverses is a real forward edge
read backwards and the stitched route is always traversable. The query
succeeds the moment one walker steps onto any node the other has
visited; the two half-paths are joined there.

Why this helps greedy specifically: greedy failures are direction-
dependent (a local minimum that traps source->target often does not trap
target->source, especially with one-way streets), and arrival is a
special case of meeting -- the target is the backward walker's first
visited node. Success is therefore at least max(forward, backward)
single-direction success, plus everything front-meeting adds, for at
most 2x the exploration.

Each walker keeps its own visited set: they are separate processes and
must not block each other -- overlap is the success condition, not a
collision. Each new node is checked against the other walker's trace as
it is added, so at meeting time the two paths share exactly one node and
the stitched route has no repeats.

Metric semantics match :mod:`compass.routing.greedy`: ``nodes_explored``
counts every distinct node either walker entered; ``path``/``cost`` are
the stitched delivered route.
"""

import numpy as np

from compass.routing import RouteResult
from compass.routing.greedy import ScoreFn, angle_score


def reverse_adjacency(adj: dict) -> dict:
    """Reversed adjacency: ``radj[v][u] == adj[u][v]``.

    On an undirected substrate this is identical to ``adj``; on a
    directed one it lets a walker traverse edges against their
    direction, which is what routing target->source requires for the
    reversed path to be forward-traversable.
    """
    radj: dict = {u: {} for u in adj}
    for u, nbrs in adj.items():
        for v, w in nbrs.items():
            radj[v][u] = w
    return radj


class _Walker:
    """One greedy walker: own adjacency, own visited trace, fixed goal."""

    def __init__(self, adj: dict, start, goal_pos: np.ndarray):
        self.adj = adj
        self.goal_pos = goal_pos
        self.current = start
        self.path = [start]
        self.cost = 0.0
        # node -> (index in path, cumulative cost there), for stitching
        self.trace = {start: (0, 0.0)}
        self.alive = True

    def step(self, coords: dict, score: ScoreFn):
        """Advance one greedy step; return the new node, or None if trapped."""
        pos = coords[self.current]
        candidates = [v for v in self.adj[self.current] if v not in self.trace]
        if not candidates:
            self.alive = False
            return None
        best = min(candidates, key=lambda v: score(pos, coords[v], self.goal_pos))
        self.cost += self.adj[self.current][best]
        self.path.append(best)
        self.trace[best] = (len(self.path) - 1, self.cost)
        self.current = best
        return best


def _stitch(fwd: _Walker, bwd: _Walker, meet) -> RouteResult:
    fi, fcost = fwd.trace[meet]
    bi, bcost = bwd.trace[meet]
    # bwd.path runs target -> ... -> meet on the reversed graph; read
    # backwards (excluding meet) it is the forward continuation to the target
    path = fwd.path[: fi + 1] + bwd.path[:bi][::-1]
    explored = len(set(fwd.path) | set(bwd.path))
    return RouteResult(path=path, cost=fcost + bcost, nodes_explored=explored, success=True)


def greedy_bidirectional(
    adj: dict,
    coords: dict,
    source,
    target,
    score: ScoreFn = angle_score,
    radj: dict | None = None,
) -> RouteResult:
    """Greedy routing from both ends at once; success when the fronts meet.

    ``radj`` is the reversed adjacency for the backward walker; pass it
    precomputed when running many queries on the same graph, otherwise it
    is built here (O(V+E)).
    """
    if source == target:
        return RouteResult(path=[source], cost=0.0, nodes_explored=1, success=True)
    if radj is None:
        radj = reverse_adjacency(adj)

    fwd = _Walker(adj, source, coords[target])
    bwd = _Walker(radj, target, coords[source])

    while fwd.alive or bwd.alive:
        for walker, other in ((fwd, bwd), (bwd, fwd)):
            if not walker.alive:
                continue
            new = walker.step(coords, score)
            if new is not None and new in other.trace:
                return _stitch(fwd, bwd, new)

    explored = len(set(fwd.path) | set(bwd.path))
    return RouteResult(path=fwd.path, cost=fwd.cost, nodes_explored=explored, success=False)
