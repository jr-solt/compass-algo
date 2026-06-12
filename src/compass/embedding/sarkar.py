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


def _bfs_tree(adj: dict, root) -> tuple[dict, dict, list]:
    """BFS spanning tree: (children, parent, placement order)."""
    children: dict = {n: [] for n in adj}
    parent: dict = {root: None}
    order = [root]
    queue = deque([root])
    while queue:
        u = queue.popleft()
        for v in adj[u]:
            if v not in parent:
                parent[v] = u
                children[u].append(v)
                order.append(v)
                queue.append(v)
    if len(parent) < len(adj):
        raise ValueError(f"{len(adj) - len(parent)} nodes unreachable from root {root!r}")
    return children, parent, order


def _place(children: dict, parent: dict, order: list, root, tau_of) -> dict:
    """Lay the tree out in the disk; ``tau_of(v)`` is the hyperbolic
    length of the edge parent(v) -> v."""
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
            step = math.tanh(tau_of(c) / 2.0)  # Euclidean radius of the step at the origin
            w = step * cmath.exp(1j * (phi + 2.0 * math.pi * (k + offset) / slots))
            pos[c] = (w + z) / (1 + z.conjugate() * w)  # translate back to u's position
    return pos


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
    children, parent, order = _bfs_tree(adj, root)

    if tau is None:
        # longer edges separate children better and never hurt, so spend
        # the whole double-precision radius budget on the deepest node
        # (see compass.geometry.hyperbolic): depth * tau <= ~30
        depth = 0
        d = dict.fromkeys(adj, 0)
        for v in order[1:]:
            d[v] = d[parent[v]] + 1
            depth = max(depth, d[v])
        tau = 30.0 / max(1, depth)

    pos = _place(children, parent, order, root, lambda _c: tau)
    return {n: np.array([p.real, p.imag]) for n, p in pos.items()}


def _mobius_add(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Mobius addition in the d-dimensional Poincare ball (gyrovector form).

    ``_mobius_add(z, w)`` translates ``w`` by ``z`` (the isometry moving
    the origin to ``z``); ``_mobius_add(-z, w)`` moves ``z``'s frame to
    the origin. Reduces to (w + z)/(1 + conj(z) w) in 2D.
    """
    # factored form: 1 + 2<a,b> + |b|^2 = |a+b|^2 + (1-|a|^2) and
    # 1 + 2<a,b> + |a|^2|b|^2 = |a+b|^2 + (1-|a|^2)(1-|b|^2), so every
    # term is non-negative - the textbook form cancels catastrophically
    # when translating a nearby near-rim point to the origin
    s = a + b
    ss = float(s @ s)
    da = 1.0 - float(a @ a)
    db = 1.0 - float(b @ b)
    return ((ss + da) * a + da * b) / (ss + da * db)


def _rotation_to(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Orthogonal matrix mapping unit vector ``u`` to unit vector ``v``."""
    c = float(u @ v)
    if c < -1.0 + 1e-12:
        return np.eye(len(u)) - 2.0 * np.outer(u, u)  # u -> -u reflection
    w = u + v
    return np.eye(len(u)) - np.outer(w, w) / (1.0 + c) + 2.0 * np.outer(v, u)


def _min_angle(x: np.ndarray) -> float:
    """Smallest pairwise angle (radians) among unit vectors ``x``."""
    gram = x @ x.T - 2.0 * np.eye(len(x))
    return float(np.arccos(np.clip(gram.max(), -1.0, 1.0)))


def _sphere_points(k: int, dim: int, seed: int) -> np.ndarray:
    """k approximately uniformly separated unit vectors on the (dim-1)-sphere.

    Seeded random start + pairwise repulsion; deterministic per (k, dim,
    seed) so every node with the same fan-out reuses the same code,
    rotated into its own frame.

    Separation is verified, not assumed: a sphere code must do at least
    as well as its equatorial circle, so the result must reach 90% of
    the circle's equal-angle spacing 2*pi/k (the 10% slack absorbs
    repulsion's convergence tolerance at small k, where the circle
    arrangement is itself optimal). Failing codes are retried with more
    iterations and fresh seeds before raising.
    """
    if k == 1:
        e = np.zeros(dim)
        e[0] = 1.0
        return e[None, :]

    floor = 0.9 * (2.0 * math.pi / k)

    if dim == 3 and k >= 16:
        # repulsion destabilizes at large fan-outs (the inverse-cube force
        # with a global step blasts nearest pairs apart and re-collides
        # them); the golden-spiral lattice is deterministic, O(k), and
        # near-optimal (~3/sqrt(k) separation, far above the floor)
        i = np.arange(k)
        z = 1.0 - 2.0 * (i + 0.5) / k
        r = np.sqrt(1.0 - z * z)
        phi = math.pi * (3.0 - math.sqrt(5.0)) * i
        x = np.column_stack([r * np.cos(phi), r * np.sin(phi), z])
        if _min_angle(x) >= floor:
            return x

    if dim >= 4 and k >= 256:
        # high-dimensional spheres are roomy: at this size a random code
        # already clears the circle floor by an order of magnitude, and
        # O(k^2)-per-iteration repulsion on multi-thousand fan-outs is
        # all cost for no needed gain
        rng = np.random.default_rng(seed + 7919 * k)
        x = rng.standard_normal((k, dim))
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        if _min_angle(x) >= floor:
            return x

    best: np.ndarray | None = None
    best_angle = -1.0
    for attempt, iters in enumerate((100, 300, 1000)):
        rng = np.random.default_rng(seed + 7919 * k + 104729 * attempt)
        x = rng.standard_normal((k, dim))
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        for _ in range(iters):
            diff = x[:, None, :] - x[None, :, :]
            dist = np.linalg.norm(diff, axis=2) + np.eye(k)  # avoid self-division
            x += (0.3 / k) * (diff / dist[..., None] ** 3).sum(axis=1)
            x /= np.linalg.norm(x, axis=1, keepdims=True)
        angle = _min_angle(x)
        if angle > best_angle:
            best, best_angle = x, angle
        if best_angle >= floor:
            return best
    raise ValueError(
        f"sphere code for k={k}, dim={dim} reached min angle {best_angle:.4f} "
        f"< floor {floor:.4f} after retries"
    )


def _ideal_polygon_radius(m: float) -> float:
    """Center-to-side distance of an ideal m-gon (Blasius et al. Lemma 3.2).

    The least radius at which directions 2*pi/m apart stay separated by
    their perpendicular bisectors. ~log(m) for large m; requires m >= 3
    (the 2-gon degenerates to 0).
    """
    x = math.pi / max(m, 3.0)
    return 2.0 * math.atanh(1.0 / math.cos(x) - math.tan(x))


def sarkar_nd_coords(
    adj: dict,
    root=None,
    tau: float | None = None,
    dim: int = 3,
    seed: int = 42,
    tree_adj: dict | None = None,
    adaptive: bool = False,
) -> dict[int, np.ndarray]:
    """Sarkar embedding in the d-dimensional Poincare ball.

    Identical construction to :func:`sarkar_coords` except children fan
    out on a (dim-1)-sphere instead of a circle - a sphere has vastly
    more angular room, which attacks crowding directly: the radial
    precision budget (depth * tau <= ~30) is dimension-independent, but
    sibling *separation* at a given tau grows with dimension. The parent
    direction still takes one slot (the spherical code is rotated so its
    first point faces the parent).

    ``tree_adj``: optional adjacency of a spanning tree over the same
    nodes to embed instead of the BFS tree of ``adj`` (the spanning-tree
    choice is the dominant stretch lever - Blasius et al. 2020). The
    root and depth budget are then derived from that tree.

    ``adaptive``: degree-adaptive edge lengths, the d-dimensional
    generalization of Blasius et al.'s adaptive embedding. Each tree
    node's fan-out k has a measured sphere-code minimum angle theta_k;
    any two directions span a totally geodesic 2D plane, so the 2D
    ideal-polygon radius applies with effective polygon size
    m_eff = 2*pi/theta_k, and the edge gets length
    2*max(ell(parent), ell(child)). Hubs get long edges (separation
    where needed), leaves short ones (budget saved); the max radius is
    whatever the tree's degree profile demands rather than a fixed 30 -
    measure it. In 2D this reduces exactly to their construction.
    ``tau`` is ignored when adaptive.
    """
    if dim < 2:
        raise ValueError("dim must be >= 2")
    source = tree_adj if tree_adj is not None else adj
    if root is None:
        root = _approx_center(source)
    children, parent, order = _bfs_tree(source, root)

    if adaptive:
        tdeg = {
            v: len(children[v]) + (0 if parent[v] is None else 1) for v in order
        }
        ell_cache: dict[int, float] = {}

        def ell(v) -> float:
            k = tdeg[v]
            if k < 2:
                return 0.0  # a leaf imposes no separation of its own
            if k not in ell_cache:
                theta = _min_angle(_sphere_points(k, dim, seed))
                ell_cache[k] = _ideal_polygon_radius(2.0 * math.pi / theta)
            return ell_cache[k]

        def tau_of(c) -> float:
            return 2.0 * max(ell(parent[c]), ell(c))

    else:
        if tau is None:
            d = dict.fromkeys(adj, 0)
            depth = 0
            for v in order[1:]:
                d[v] = d[parent[v]] + 1
                depth = max(depth, d[v])
            tau = 30.0 / max(1, depth)
        fixed_tau = tau

        def tau_of(c) -> float:
            return fixed_tau

    # the gyrovector form rounds less kindly than 2D complex division at
    # the rim, so project every point back inside the representable ball
    # (the same 1e-12 edge the precision budget already targets)
    max_norm = 1.0 - 1e-12

    pos: dict = {root: np.zeros(dim)}
    for u in order:
        kids = children[u]
        if not kids:
            continue
        z = pos[u]
        if u == root:
            dirs = _sphere_points(len(kids), dim, seed)
        else:
            w_parent = _mobius_add(-z, pos[parent[u]])
            nrm = np.linalg.norm(w_parent)
            if nrm < 1e-15:  # parent indistinguishable at this precision
                p_hat = np.zeros(dim)
                p_hat[0] = 1.0
            else:
                p_hat = w_parent / nrm
            pts = _sphere_points(len(kids) + 1, dim, seed)
            dirs = pts[1:] @ _rotation_to(pts[0], p_hat).T
        for direction, c in zip(dirs, kids, strict=True):
            p = _mobius_add(z, math.tanh(tau_of(c) / 2.0) * direction)
            n = float(np.linalg.norm(p))
            if n >= max_norm:
                p = p * (max_norm / n)
            pos[c] = p

    return pos


def weighted_sarkar_coords(
    adj: dict,
    root=None,
    scale: str = "linear",
    budget: float = 30.0,
) -> dict[int, np.ndarray]:
    """Sarkar embedding with edge weights as radial step lengths.

    Each tree edge gets a hyperbolic length proportional to its weight
    (``scale="linear"``) or to log1p(weight) (``"log"``, for heavy-tailed
    weights), normalized so the heaviest root-to-leaf path spends exactly
    the double-precision radius ``budget``. Tree-path distances then
    compose: the hyperbolic distance between two nodes approximates the
    (scaled) weighted length of their tree path - the metric-honest
    version of the fixed-step construction, putting distance on the
    radial channel where Phases 3b-5f showed it must live.
    """
    if scale not in ("linear", "log"):
        raise ValueError(f"unknown weight scale: {scale!r}")
    if root is None:
        root = _approx_center(adj)
    children, parent, order = _bfs_tree(adj, root)

    scaled = {
        v: adj[parent[v]][v] if scale == "linear" else math.log1p(adj[parent[v]][v])
        for v in order[1:]
    }
    wdepth = dict.fromkeys(adj, 0.0)
    for v in order[1:]:
        wdepth[v] = wdepth[parent[v]] + scaled[v]
    factor = budget / max(wdepth.values())

    pos = _place(children, parent, order, root, lambda c: scaled[c] * factor)
    return {n: np.array([p.real, p.imag]) for n, p in pos.items()}
