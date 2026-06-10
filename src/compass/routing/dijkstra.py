"""Dijkstra baseline over the shared adjacency-dict substrate.

Standard binary-heap implementation with lazy deletion. ``nodes_explored``
counts settled nodes (popped from the heap and finalized), which is the
canonical measure of how much of the graph the search had to touch.
"""

import heapq
import itertools
import math

from compass.routing import RouteResult


def dijkstra(adj: dict, source, target) -> "RouteResult":
    if source == target:
        return RouteResult(path=[source], cost=0.0, nodes_explored=1, success=True)

    dist = {source: 0.0}
    prev: dict = {}
    settled: set = set()
    counter = itertools.count()  # tie-breaker so nodes are never compared
    heap: list = [(0.0, next(counter), source)]

    while heap:
        d, _, u = heapq.heappop(heap)
        if u in settled:
            continue
        settled.add(u)

        if u == target:
            path = [u]
            while path[-1] != source:
                path.append(prev[path[-1]])
            path.reverse()
            return RouteResult(path=path, cost=d, nodes_explored=len(settled), success=True)

        for v, w in adj[u].items():
            if v in settled:
                continue
            nd = d + w
            if nd < dist.get(v, math.inf):
                dist[v] = nd
                prev[v] = u
                heapq.heappush(heap, (nd, next(counter), v))

    return RouteResult(path=None, cost=math.inf, nodes_explored=len(settled), success=False)


def single_source_distances(adj: dict, source) -> dict:
    """Shortest-path distance from ``source`` to every reachable node."""
    dist = {source: 0.0}
    settled: set = set()
    counter = itertools.count()
    heap: list = [(0.0, next(counter), source)]
    while heap:
        d, _, u = heapq.heappop(heap)
        if u in settled:
            continue
        settled.add(u)
        for v, w in adj[u].items():
            nd = d + w
            if v not in settled and nd < dist.get(v, math.inf):
                dist[v] = nd
                heapq.heappush(heap, (nd, next(counter), v))
    return dist
