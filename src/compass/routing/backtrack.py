"""Greedy routing with packet memory and backtracking.

Same local scoring as :mod:`compass.routing.greedy`, but when the packet
gets trapped it retreats to the previous node and tries the next-best
untried neighbor. Equivalent to depth-first search ordered by the score
function with a global visited set, so it is complete: if any route
exists, one is found.

Metric semantics:

- ``path``/``cost``: the final delivered route (dead-end detours removed)
- ``nodes_explored``: every distinct node the packet entered, including
  abandoned branches -- the honest comparison against Dijkstra's settled count
- ``backtracks``: number of retreat steps taken
"""

import math
from collections.abc import Iterator

from compass.routing import RouteResult
from compass.routing.greedy import ScoreFn, angle_score


def greedy_backtrack(
    adj: dict,
    coords: dict,
    source,
    target,
    score: ScoreFn = angle_score,
) -> RouteResult:
    if source == target:
        return RouteResult(path=[source], cost=0.0, nodes_explored=1, success=True)

    target_pos = coords[target]

    def ordered_neighbors(node) -> Iterator:
        pos = coords[node]
        return iter(sorted(adj[node], key=lambda v: score(pos, coords[v], target_pos)))

    visited = {source}
    path = [source]
    untried = [ordered_neighbors(source)]
    backtracks = 0

    while path:
        if path[-1] == target:
            cost = sum(adj[u][v] for u, v in zip(path, path[1:], strict=False))
            return RouteResult(
                path=path,
                cost=cost,
                nodes_explored=len(visited),
                success=True,
                backtracks=backtracks,
            )

        advanced = False
        for v in untried[-1]:
            if v not in visited:
                visited.add(v)
                path.append(v)
                untried.append(ordered_neighbors(v))
                advanced = True
                break
        if not advanced:
            # trapped: retreat to the previous node and try its next-best branch
            path.pop()
            untried.pop()
            backtracks += 1

    return RouteResult(
        path=None,
        cost=math.inf,
        nodes_explored=len(visited),
        success=False,
        backtracks=backtracks,
    )
