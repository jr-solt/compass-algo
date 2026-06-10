"""Coordinate embedding generators.

Modules:

- ``layouts``   -- Euclidean embeddings via networkx spring / Kamada-Kawai layouts
- ``pivot_mds`` -- landmark MDS: scalable graph-distance embedding (Phase 3)
- ``sarkar``    -- constructive hyperbolic embedding: Sarkar's combinatorial
  construction on a spanning tree, mapped into the Poincare disk (planned)

All generators take a fixed random seed for reproducibility.
"""

from compass.embedding.layouts import kamada_kawai_coords, spring_coords
from compass.embedding.pivot_mds import landmark_mds_coords, select_landmarks

__all__ = ["kamada_kawai_coords", "landmark_mds_coords", "select_landmarks", "spring_coords"]
