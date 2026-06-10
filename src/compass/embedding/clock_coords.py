"""Clock coordinates: one-pass BFS embeddings built from clock readings.

A random root is placed at the origin; BFS expands outward, placing every
still-unplaced neighbor one unit step away from its parent, in a direction
given by a clock reading on the connecting edge. First placement wins.
Construction is O(V + E) -- the linear-time answer to Kamada-Kawai's
all-pairs cost and landmark MDS's scrambled local neighborhoods.

Two readings of the clock:

- ``clock_dial_coords`` (the project's clock concept): the degrees on the
  edge encode *real-world distance*, dial-calibrated so 0 deg = zero
  distance and 180 deg = y, the largest distance between two connected
  nodes. Direction has no geographic meaning; a node's position is a
  signature of the edge-length sequence along its BFS path. Needs only
  edge weights -- works on abstract graphs with no geometry at all.
  (Geographic bearings are reserved as extra dimensions for Phase 4.)

- ``clock_bfs_coords`` (bearing variant, kept for comparison): the degrees
  are the compass bearing a node could sense toward its neighbor; lengths
  are discarded. Reproduces the true map up to scale when edge lengths
  are uniform.

Both replace metric distance with a hop-count proxy (every edge = one unit
step), so traversing an edge in reverse is the same displacement rotated
180 degrees -- reciprocity is inherent in the coordinates. Where readings
repeat or conflict, nodes clutter ("cluttering" -- earmarked for
higher-dimensional untangling later).
"""

import math
import random
from collections import deque

import numpy as np

from compass.geometry.euclidean import bearing


def _bfs_embed(adj: dict, root, edge_angle) -> dict[int, np.ndarray]:
    """Shared BFS skeleton: place neighbors at parent + unit(edge_angle(u, v))."""
    pos = {root: np.zeros(2)}
    queue = deque([root])
    while queue:
        u = queue.popleft()
        for v in adj[u]:
            if v in pos:
                continue
            theta = edge_angle(u, v)
            pos[v] = pos[u] + np.array([math.cos(theta), math.sin(theta)])
            queue.append(v)

    missing = len(adj) - len(pos)
    if missing:
        raise ValueError(f"{missing} nodes unreachable from root {root!r}")
    return pos


def clock_dial_coords(
    adj: dict,
    root=None,
    seed: int = 42,
    y: float | None = None,
    scale: str = "linear",
) -> dict[int, np.ndarray]:
    """Embed every node by integrating distance-dial readings with unit steps.

    The direction of each unit step is the edge's dial angle, measured
    clockwise from 12 o'clock: theta = 180 deg * dial(edge_length). ``y``
    defaults to the largest edge weight in the graph (the largest distance
    between two connected nodes). Uses edge weights only -- no geometry.

    ``scale`` matches the clock_score dials: ``linear`` reads degrees
    proportional to length; ``log`` spreads the short edges that dominate
    road networks (without it most streets read near 0 deg and the
    embedding collapses toward a line).
    """
    if scale not in ("linear", "log"):
        raise ValueError(f"unknown dial scale: {scale!r}")
    rng = random.Random(seed)
    if root is None:
        root = rng.choice(list(adj))
    if y is None:
        y = max(max(nbrs.values()) for nbrs in adj.values() if nbrs)

    def edge_angle(u, v) -> float:
        d = adj[u][v]
        frac = d / y if scale == "linear" else math.log1p(d) / math.log1p(y)
        # clockwise from 12 o'clock: 0 deg -> north (0, 1), 180 deg -> south
        dial = math.pi * min(frac, 1.0)
        return math.pi / 2 - dial  # in atan2 convention: north is pi/2

    return _bfs_embed(adj, root, edge_angle)


def clock_bfs_coords(
    adj: dict,
    true_coords: dict,
    root=None,
    seed: int = 42,
) -> dict[int, np.ndarray]:
    """Embed every node by integrating neighbor bearings with unit steps.

    ``true_coords`` is consulted only for the local bearing between
    adjacent nodes -- the quantity a node could sense on its own -- never
    for positions or distances. Requires the graph to be reachable from
    ``root`` (e.g. a strongly connected component).
    """
    rng = random.Random(seed)
    if root is None:
        root = rng.choice(list(adj))

    def edge_angle(u, v) -> float:
        return bearing(true_coords[u], true_coords[v])

    return _bfs_embed(adj, root, edge_angle)
