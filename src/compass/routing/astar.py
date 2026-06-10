"""A* over the shared substrate with a coordinate heuristic.

h(v) = embedding distance from v to the target. With ground-truth
coordinates and Euclidean edge weights this is admissible (straight-line
distance never overestimates), so A* returns optimal paths while settling
fewer nodes than Dijkstra. With layout-generated coordinates the heuristic
can overestimate (arbitrary embedding scale), making A* inadmissible:
faster but no longer optimal -- report stretch, don't assume 1.0.
"""

import heapq
import itertools
import math

from compass.geometry.euclidean import distance
from compass.routing import RouteResult


def astar(adj: dict, coords: dict, source, target) -> RouteResult:
    if source == target:
        return RouteResult(path=[source], cost=0.0, nodes_explored=1, success=True)

    target_pos = coords[target]
    g = {source: 0.0}
    prev: dict = {}
    settled: set = set()
    counter = itertools.count()
    heap: list = [(distance(coords[source], target_pos), next(counter), source)]

    while heap:
        _, _, u = heapq.heappop(heap)
        if u in settled:
            continue
        settled.add(u)

        if u == target:
            path = [u]
            while path[-1] != source:
                path.append(prev[path[-1]])
            path.reverse()
            return RouteResult(
                path=path, cost=g[u], nodes_explored=len(settled), success=True
            )

        for v, w in adj[u].items():
            if v in settled:
                continue
            ng = g[u] + w
            if ng < g.get(v, math.inf):
                g[v] = ng
                prev[v] = u
                f = ng + distance(coords[v], target_pos)
                heapq.heappush(heap, (f, next(counter), v))

    return RouteResult(path=None, cost=math.inf, nodes_explored=len(settled), success=False)
