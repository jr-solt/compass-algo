"""Clock 3D: dial-slope accommodation, reversal consistency, completeness."""

import math

import numpy as np
import pytest

from compass.embedding import clock3d_coords
from compass.graph import from_networkx, toy_geometric_graph


def dial_slope(w: float, wmax: float) -> float:
    return math.tan(math.pi * min(math.log1p(w) / math.log1p(wmax), 1.0))


def test_tree_satisfies_slope_equations_exactly():
    # path 0-1-2, generic x spacing: no cycles, so least squares fits exactly
    adj = {0: {1: 5.0}, 1: {0: 5.0, 2: 100.0}, 2: {1: 100.0}}
    true_coords = {0: np.array([0.0, 0.0]), 1: np.array([10.0, 3.0]), 2: np.array([25.0, 7.0])}
    coords = clock3d_coords(adj, true_coords)
    for u, v, w in [(0, 1, 5.0), (1, 2, 100.0)]:
        dx = coords[v][0] - coords[u][0]
        dy = coords[v][1] - coords[u][1]
        assert dy == pytest.approx(dx * dial_slope(w, 100.0), abs=1e-6)


def test_xz_is_the_true_map_and_reversal_consistent():
    adj = {0: {1: 2.0}, 1: {0: 2.0}}
    true_coords = {0: np.array([1.0, 2.0]), 1: np.array([4.0, 6.0])}
    coords = clock3d_coords(adj, true_coords)
    for v in adj:
        assert coords[v][0] == true_coords[v][0]  # x = east
        assert coords[v][2] == true_coords[v][1]  # z = north
    # both edge orientations impose the same slope equation (tan period 180)
    dx, dy = coords[1][0] - coords[0][0], coords[1][1] - coords[0][1]
    assert -dy == pytest.approx(-dx * dial_slope(2.0, 2.0), abs=1e-9)


def test_slope_cap_keeps_pole_edges_finite():
    # weight chosen so the log dial sits at ~90 deg, where tan blows up
    wmax = 1000.0
    w_pole = math.expm1(0.5 * math.log1p(wmax))
    adj = {0: {1: w_pole}, 1: {0: w_pole, 2: wmax}, 2: {1: wmax}}
    true_coords = {0: np.array([0.0, 0.0]), 1: np.array([50.0, 0.0]), 2: np.array([60.0, 0.0])}
    coords = clock3d_coords(adj, true_coords, slope_cap=20.0)
    ys = np.array([coords[v][1] for v in adj])
    assert np.all(np.isfinite(ys))
    assert abs(coords[1][1] - coords[0][1]) <= 50.0 * 20.0 + 1e-6


def test_complete_and_finite_on_cyclic_toy_graph():
    sub = from_networkx(toy_geometric_graph(n=80, radius=0.2, seed=3))
    coords = clock3d_coords(sub.adj, sub.coords, dial_weight=1.0)
    assert len(coords) == len(sub.adj)
    arr = np.array([coords[v] for v in sub.adj])
    assert np.all(np.isfinite(arr))
    assert arr.shape[1] == 3
    # dial_weight=1.0: y channel rescaled to the geographic RMS spread
    geo = arr[:, [0, 2]] - arr[:, [0, 2]].mean(axis=0)
    geo_rms = math.sqrt(float((geo**2).sum(axis=1).mean()))
    y_rms = math.sqrt(float((arr[:, 1] ** 2).mean()))
    assert y_rms == pytest.approx(geo_rms, rel=1e-6)
