"""Routing algorithms over the shared adjacency-dict substrate.

Planned modules:

- ``dijkstra``  -- baseline; correctness checked against networkx as oracle
- ``astar``     -- coordinate-heuristic A*
- ``greedy``    -- local directional routing (distance and distance+angle scoring)
- ``backtrack`` -- greedy routing with packet memory and backtracking

Each router returns the path found, the count of nodes explored, and a
success flag, so :mod:`compass.metrics` can compare them uniformly.
"""
