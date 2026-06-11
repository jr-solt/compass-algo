"""Coordinate embedding generators.

Modules:

- ``layouts``      -- Euclidean embeddings via networkx spring / Kamada-Kawai layouts
- ``pivot_mds``    -- landmark MDS: scalable graph-distance embedding (Phase 3)
- ``clock_coords`` -- one-pass BFS clock embeddings: distance-dial degrees
  (the clock concept; weights only) and bearing dead reckoning (Phase 3b)
- ``compose``      -- stack coordinate systems into higher dimensions with
  per-block normalization (geography + dial at 50/50, Phase 3c)
- ``sarkar``       -- combinatorial hyperbolic embedding of a BFS spanning
  tree into the Poincare disk (Phase 4)
- ``sarkar``    -- constructive hyperbolic embedding: Sarkar's combinatorial
  construction on a spanning tree, mapped into the Poincare disk (planned)

All generators take a fixed random seed for reproducibility.
"""

from compass.embedding.clock_coords import clock_bfs_coords, clock_dial_coords
from compass.embedding.compose import stack_coords
from compass.embedding.layouts import kamada_kawai_coords, spring_coords
from compass.embedding.pivot_mds import landmark_mds_coords, select_landmarks
from compass.embedding.sarkar import sarkar_coords

__all__ = [
    "clock_bfs_coords",
    "clock_dial_coords",
    "kamada_kawai_coords",
    "landmark_mds_coords",
    "sarkar_coords",
    "select_landmarks",
    "spring_coords",
    "stack_coords",
]
