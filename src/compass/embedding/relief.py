"""Relief embedding: road curvature lifted onto the y axis, 1 m for 1 m.

User spec (Phase 5e): the geographic map stays the flat plane (x east,
z north - the plane a Delaunay triangulation of the nodes would live
in); the third axis absorbs each road's *curvature*. A straight road
(length equal to the straight-line chord between its endpoints) stays
flat; a winding road must bulge out of plane far enough that its
embedded length matches its true length. The translation is linear and
unit-preserving: every meter of excess road becomes a meter of
displacement, so each edge demands

    |y_v - y_u| = sqrt(w**2 - chord**2)

What distinguishes this from the (closed) clock program: the distance
information lands on a *length* channel, which is symmetric under edge
reversal, and the solved y aggregates excess globally - a node beyond a
winding region is lifted in a way the router cannot compute from its own
incident edges. It is the Euclidean analog of weighted Sarkar: geometry
bent to make embedded distances honest about travel cost.

The absolute-value constraint is non-convex (signs are free), so it is
solved by 1D stress majorization: fix signs from the current y, solve
the resulting linear least squares (exact on trees), re-read signs,
repeat until the signs stabilize. Cycles over-determine the system and
keep some residual stress, reported by the optional callback.
"""

import math
import random

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsqr


def relief_coords(
    adj: dict,
    true_coords: dict,
    iterations: int = 50,
    seed: int = 42,
    target: str = "excess",
    y_scale: float | None = None,
) -> dict[int, np.ndarray]:
    """3D embedding (x, y, z) = (plane axis 0, lift, plane axis 1).

    ``target`` selects what y must absorb per edge: ``"excess"`` is the
    Phase 5e relief, |dy| = sqrt(w^2 - chord^2), for a plane that already
    carries the metric; ``"weight"`` is the Phase 5f topology-plane
    variant, |dy| = w - the plane is pure connectivity and the *entire*
    distance lands on y. ``y_scale``: if set, rescale y's RMS spread to
    ``y_scale`` times the plane's RMS spread (needed when the plane is a
    unitless layout rather than meters; checks the channel has real
    content first - the Phase 5c amplified-zero footgun).
    """
    if target not in ("excess", "weight"):
        raise ValueError(f"unknown lift target: {target!r}")
    nodes = list(adj)
    idx = {v: i for i, v in enumerate(nodes)}

    # one constraint per unordered edge; directed pairs collapse to the
    # shortest direction (matching from_osm_graphml's parallel-edge rule)
    weights: dict[tuple, float] = {}
    for u, nbrs in adj.items():
        for v, w in nbrs.items():
            key = (u, v) if idx[u] < idx[v] else (v, u)
            weights[key] = min(w, weights.get(key, math.inf))

    pairs = list(weights)
    excess = np.empty(len(pairs))
    rows, cols, vals = [], [], []
    for r, (u, v) in enumerate(pairs):
        w = weights[(u, v)]
        if target == "excess":
            du = true_coords[u][:2] - true_coords[v][:2]
            chord = float(np.hypot(du[0], du[1]))
            excess[r] = math.sqrt(max(w * w - chord * chord, 0.0))
        else:
            excess[r] = w
        rows += [r, r]
        cols += [idx[v], idx[u]]
        vals += [1.0, -1.0]
    a = coo_matrix((vals, (rows, cols)), shape=(len(pairs), len(nodes))).tocsr()

    rng = random.Random(seed)
    y = np.array([rng.gauss(0.0, 1.0) for _ in nodes])
    signs = np.zeros(len(pairs))
    for _ in range(iterations):
        diff = a @ y
        new_signs = np.where(diff != 0, np.sign(diff), rng.choice((-1.0, 1.0)))
        if np.array_equal(new_signs, signs):
            break
        signs = new_signs
        y = lsqr(a, signs * excess)[0]
    y -= y.mean()

    if y_scale is not None:
        plane = np.asarray([true_coords[v][:2] for v in nodes], dtype=float)
        plane -= plane.mean(axis=0)
        plane_rms = math.sqrt(float((plane**2).sum(axis=1).mean()))
        y_rms = math.sqrt(float((y**2).mean()))
        if y_rms <= 1e-12 * plane_rms:
            raise ValueError("lift channel has no content; refusing to rescale noise")
        y *= y_scale * plane_rms / y_rms

    return {
        v: np.array([true_coords[v][0], y[i], true_coords[v][1]], dtype=float)
        for i, v in enumerate(nodes)
    }
