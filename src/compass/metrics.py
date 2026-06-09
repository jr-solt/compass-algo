"""Experiment metrics, computed uniformly for every router.

- path optimality: found path weight / Dijkstra-optimal weight (stretch)
- nodes explored: primary efficiency metric (implementation-independent)
- runtime: secondary, wall-clock, reported but not headlined
- success rate: fraction of queries where a path was found

Results are written as CSV rows (one per query x algorithm) to ``results/``.
"""
