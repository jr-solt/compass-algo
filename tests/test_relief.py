"""Relief embedding: exact lift on trees, flat straight roads, completeness."""

import numpy as np
import pytest

from compass.embedding import relief_coords
from compass.graph import from_networkx, toy_geometric_graph


def test_single_winding_edge_lifts_to_true_length():
    # chord 3, road 5 -> |dy| = 4 and the embedded 3D length equals the road
    adj = {0: {1: 5.0}, 1: {0: 5.0}}
    true_coords = {0: np.array([0.0, 0.0]), 1: np.array([3.0, 0.0])}
    coords = relief_coords(adj, true_coords)
    assert abs(coords[1][1] - coords[0][1]) == pytest.approx(4.0, abs=1e-6)
    assert np.linalg.norm(coords[1] - coords[0]) == pytest.approx(5.0, abs=1e-6)


def test_straight_roads_stay_flat():
    adj = {0: {1: 3.0}, 1: {0: 3.0, 2: 4.0}, 2: {1: 4.0}}
    true_coords = {
        0: np.array([0.0, 0.0]),
        1: np.array([3.0, 0.0]),
        2: np.array([3.0, 4.0]),
    }
    coords = relief_coords(adj, true_coords)
    for v in adj:
        assert coords[v][1] == pytest.approx(0.0, abs=1e-9)


def test_path_of_winding_roads_exact_on_tree():
    # excesses 4 and 12: tree constraints are satisfiable exactly
    adj = {0: {1: 5.0}, 1: {0: 5.0, 2: 13.0}, 2: {1: 13.0}}
    true_coords = {
        0: np.array([0.0, 0.0]),
        1: np.array([3.0, 0.0]),
        2: np.array([8.0, 0.0]),
    }
    coords = relief_coords(adj, true_coords)
    assert abs(coords[1][1] - coords[0][1]) == pytest.approx(4.0, abs=1e-6)
    assert abs(coords[2][1] - coords[1][1]) == pytest.approx(12.0, abs=1e-6)


def test_weight_target_absorbs_full_distance():
    # topology-plane mode: |dy| = w regardless of chord
    adj = {0: {1: 5.0}, 1: {0: 5.0}}
    true_coords = {0: np.array([0.0, 0.0]), 1: np.array([3.0, 0.0])}
    coords = relief_coords(adj, true_coords, target="weight")
    assert abs(coords[1][1] - coords[0][1]) == pytest.approx(5.0, abs=1e-6)


def test_y_scale_balances_channels_and_guards_empty_lift():
    adj = {0: {1: 5.0}, 1: {0: 5.0, 2: 7.0}, 2: {1: 7.0}}
    true_coords = {
        0: np.array([0.0, 0.0]),
        1: np.array([3.0, 1.0]),
        2: np.array([5.0, 4.0]),
    }
    coords = relief_coords(adj, true_coords, target="weight", y_scale=1.0)
    arr = np.array([coords[v] for v in adj])
    plane = arr[:, [0, 2]] - arr[:, [0, 2]].mean(axis=0)
    plane_rms = np.sqrt((plane**2).sum(axis=1).mean())
    y_rms = np.sqrt((arr[:, 1] ** 2).mean())
    assert y_rms == pytest.approx(plane_rms, rel=1e-6)
    # zero-weight edges -> empty lift channel must refuse to rescale (5c footgun)
    flat = {u: {v: 0.0 for v in nbrs} for u, nbrs in adj.items()}
    with pytest.raises(ValueError, match="no content"):
        relief_coords(flat, true_coords, target="weight", y_scale=1.0)


def test_complete_finite_and_deterministic_on_toy_graph():
    sub = from_networkx(toy_geometric_graph(n=80, radius=0.2, seed=3))
    # toy edges are straight (weight == chord), so perturb weights to wind them
    adj = {u: {v: w * 1.5 for v, w in nbrs.items()} for u, nbrs in sub.adj.items()}
    a = relief_coords(adj, sub.coords, seed=7)
    b = relief_coords(adj, sub.coords, seed=7)
    assert len(a) == len(adj)
    arr = np.array([a[v] for v in adj])
    assert np.all(np.isfinite(arr)) and arr.shape[1] == 3
    for v in adj:
        assert a[v] == pytest.approx(b[v])
    # xz must remain the untouched true map
    for v in adj:
        assert a[v][0] == sub.coords[v][0]
        assert a[v][2] == sub.coords[v][1]
