"""Euclidean coordinate embeddings from graph layouts.

These produce the "dishonest" coordinates Phase 2 tests routing against:
positions derived from graph structure rather than ground truth.

- ``kamada_kawai_coords``: distance-respecting -- treats edge weights as
  target distances (via shortest paths), so geometry should approximate
  graph distance well.
- ``spring_coords``: topology-only -- edge weights are deliberately
  ignored, because spring_layout interprets weight as attraction
  *strength* (the inverse of our distance semantics). This is the harsher
  test: coordinates from connectivity alone.
"""

import networkx as nx
import numpy as np


def kamada_kawai_coords(graph: nx.Graph) -> dict[int, np.ndarray]:
    pos = nx.kamada_kawai_layout(graph, weight="weight")
    return {node: np.asarray(p, dtype=float) for node, p in pos.items()}


def spring_coords(graph: nx.Graph, seed: int = 42) -> dict[int, np.ndarray]:
    pos = nx.spring_layout(graph, seed=seed, weight=None)
    return {node: np.asarray(p, dtype=float) for node, p in pos.items()}
