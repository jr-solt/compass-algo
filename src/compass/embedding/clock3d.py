"""Clock 3D: compass directions on the xz plane, the distance dial on the xy plane.

The two-pass construction (user spec, Phase 5b). Pass 1, at every node:
record each incident edge's *direction* (compass bearing) and its
*distance-angle* (the log dial from clock_dial_coords: 0 deg = zero
length, 180 deg = the longest edge). Pass 2: place (x, y, z) so that both
families of requirements hold simultaneously -- x/z carry physical
direction (x grows east, z grows north), while the step angle in the xy
plane encodes the edge's length.

What makes this solvable where flat distance-as-angle was not: the dial
enters the xy plane as a *slope*, dy/dx = tan(dial), and tan has period
180 degrees -- so both endpoints of an edge agree on the same equation
and the reversal contradiction of the 2D dial cancels. Each edge then
contributes one linear constraint

    y_v - y_u = (x_v - x_u) * tan(dial(w_uv))

The direction constraints on xz are satisfied *exactly* by the true map
(bearings fix every edge direction; cycle closure then pins lengths, so
the true coordinates are the solution, not a shortcut). The dial
constraints on y are solved in least squares: trees fit exactly, cycles
over-determine and the solver distributes the residual.

Known limits, inherited from the spec rather than the solver: a
north-south edge (dx ~ 0) has no x-extent to express its slope, so its
dial collapses to y_v = y_u; and tan makes the encoding non-monotone in
length (slope 0 at both dial 0 and dial 180, a pole at 90).
"""

import math

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsqr


def clock3d_coords(
    adj: dict,
    true_coords: dict,
    scale: str = "log",
    slope_cap: float = 20.0,
    dial_weight: float | None = None,
) -> dict[int, np.ndarray]:
    """3D embedding: (x, y, z) = (east, dial channel, north).

    ``slope_cap`` clips tan(dial) near the 90-degree pole so a single
    median-length edge cannot dominate the least squares. ``dial_weight``:
    None keeps y in native units (the literal least-squares fit of the
    angle requirements); a float rescales y's RMS spread to
    ``dial_weight`` times the geographic RMS spread (the Phase 3c channel-
    balancing convention).
    """
    if scale not in ("linear", "log"):
        raise ValueError(f"unknown dial scale: {scale!r}")
    nodes = list(adj)
    idx = {v: i for i, v in enumerate(nodes)}
    wmax = max(max(nbrs.values()) for nbrs in adj.values() if nbrs)

    def slope(w: float) -> float:
        frac = w / wmax if scale == "linear" else math.log1p(w) / math.log1p(wmax)
        dial = math.pi * min(frac, 1.0)
        return float(np.clip(math.tan(dial), -slope_cap, slope_cap))

    # one equation per directed edge: y_v - y_u = dx * tan(dial)
    rows, cols, vals, rhs = [], [], [], []
    for u, nbrs in adj.items():
        for v, w in nbrs.items():
            r = len(rhs)
            rows += [r, r]
            cols += [idx[v], idx[u]]
            vals += [1.0, -1.0]
            rhs.append((true_coords[v][0] - true_coords[u][0]) * slope(w))

    a = coo_matrix((vals, (rows, cols)), shape=(len(rhs), len(nodes))).tocsr()
    y = lsqr(a, np.asarray(rhs))[0]
    y -= y.mean()

    if dial_weight is not None:
        geo = np.asarray([true_coords[v][:2] for v in nodes], dtype=float)
        geo -= geo.mean(axis=0)
        geo_rms = math.sqrt(float((geo**2).sum(axis=1).mean()))
        y_rms = math.sqrt(float((y**2).mean()))
        if y_rms > 0:
            y *= dial_weight * geo_rms / y_rms

    return {
        v: np.array([true_coords[v][0], y[i], true_coords[v][1]], dtype=float)
        for i, v in enumerate(nodes)
    }
