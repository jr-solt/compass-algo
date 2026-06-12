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
- ``clock3d``      -- two-pass 3D clock: compass map on xz, distance dial as
  least-squares slopes on xy (Phase 5b)
- ``relief``       -- road curvature lifted onto y, 1 m per excess meter, so
  embedded edge lengths match true road lengths (Phase 5e)

All generators take a fixed random seed for reproducibility.
"""

from compass.embedding.clock3d import clock3d_coords
from compass.embedding.clock_coords import clock_bfs_coords, clock_dial_coords
from compass.embedding.compose import stack_coords
from compass.embedding.layouts import kamada_kawai_coords, spring_coords
from compass.embedding.pivot_mds import landmark_mds_coords, select_landmarks
from compass.embedding.relief import relief_coords
from compass.embedding.sarkar import (
    sarkar_coords,
    sarkar_nd_coords,
    weighted_sarkar_coords,
)

__all__ = [
    "clock3d_coords",
    "clock_bfs_coords",
    "clock_dial_coords",
    "kamada_kawai_coords",
    "landmark_mds_coords",
    "relief_coords",
    "sarkar_coords",
    "sarkar_nd_coords",
    "select_landmarks",
    "spring_coords",
    "stack_coords",
    "weighted_sarkar_coords",
]
