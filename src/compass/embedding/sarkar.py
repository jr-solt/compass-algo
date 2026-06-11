"""Sarkar's combinatorial hyperbolic embedding (Poincare disk).

Embeds a BFS spanning tree: the root sits at the origin, and every child
is placed one fixed hyperbolic step (``tau``) from its parent, with the
children of a node spread at equal angles around it (the parent direction
takes one slot). Placement around a non-root node works in its own frame:
a Mobius translation moves the node to the origin, children are laid out
there, and the inverse translation moves them back.

Why this routes (Kleinberg 2007 / Sarkar 2011): with a sufficient step
length, every node's tree-neighbor toward the target is strictly closer
to the target in hyperbolic distance, so greedy distance routing makes
monotone progress along tree paths -- delivery is guaranteed on the tree,
and non-tree edges only add shortcuts. The catch is precision: the step
budget (depth x tau) must stay within double-precision range (see
compass.geometry.hyperbolic), which is the known tradeoff of the
construction (Sala et al. 2018).

Construction is O(V + E), like the clock embeddings.
"""

import cmath
import math
from collections import deque

import numpy as np


def _bfs_parents(adj: dict, start) -> tuple[dict, object]:
    """Parent map of a BFS from ``start`` and the last (farthest) node reached."""
    parent = {start: None}
    queue = deque([start])
    last = start
    while queue:
        u = queue.popleft()
        last = u
        for v in adj[u]:
            if v not in parent:
                parent[v] = u
                queue.append(v)
    return parent, last


def _approx_center(adj: dict):
    """Midpoint of a longest shortest path (double sweep).

    Rooting the spanning tree here roughly halves its depth versus an
    arbitrary root, which doubles the edge length the precision budget
    allows -- and longer edges are what make greedy routing reliable.
    """
    _, far1 = _bfs_parents(adj, next(iter(adj)))
    parent, far2 = _bfs_parents(adj, far1)
    path = [far2]
    while parent[path[-1]] is not None:
        path.append(parent[path[-1]])
    return path[len(path) // 2]


def sarkar_coords(
    adj: dict,
    root=None,
    tau: float | None = None,
) -> dict[int, np.ndarray]:
    """Embed a BFS spanning tree of ``adj`` into the Poincare disk.

    ``root`` defaults to the approximate graph center (shallowest BFS
    tree; on scale-free graphs this lands in the hub core). ``tau`` is
    the hyperbolic edge length; the default spends the double-precision
    depth budget evenly across the deepest branch.
    """
    if root is None:
        root = _approx_center(adj)

    children: dict = {n: [] for n in adj}
    parent: dict = {root: None}
    depth: dict = {root: 0}
    order = [root]
    queue = deque([root])
    while queue:
        u = queue.popleft()
        for v in adj[u]:
            if v not in parent:
                parent[v] = u
                depth[v] = depth[u] + 1
                children[u].append(v)
                order.append(v)
                queue.append(v)
    if len(parent) < len(adj):
        raise ValueError(f"{len(adj) - len(parent)} nodes unreachable from root {root!r}")

    if tau is None:
        # longer edges separate children better and never hurt, so spend
        # the whole double-precision radius budget on the deepest node
        # (see compass.geometry.hyperbolic): depth * tau <= ~30
        tau = 30.0 / max(1, max(depth.values()))

    step = math.tanh(tau / 2.0)  # Euclidean radius of one hyperbolic step from the origin
    pos: dict = {root: 0j}
    for u in order:
        kids = children[u]
        if not kids:
            continue
        z = pos[u]
        if u == root:
            slots = len(kids)
            phi = 0.0
            offset = 0
        else:
            slots = len(kids) + 1  # parent direction takes one slot
            w_parent = (pos[parent[u]] - z) / (1 - z.conjugate() * pos[parent[u]])
            phi = cmath.phase(w_parent)
            offset = 1
        for k, c in enumerate(kids):
            w = step * cmath.exp(1j * (phi + 2.0 * math.pi * (k + offset) / slots))
            pos[c] = (w + z) / (1 + z.conjugate() * w)  # translate back to u's position

    return {n: np.array([p.real, p.imag]) for n, p in pos.items()}
