"""d-dimensional Sarkar: Mobius/rotation invariants, tree-delivery theorem gate."""

import random

import networkx as nx
import numpy as np
import pytest

from compass.embedding import sarkar_nd_coords
from compass.embedding.sarkar import _mobius_add, _rotation_to, _sphere_points
from compass.geometry.hyperbolic import poincare_distance
from compass.graph import from_networkx
from compass.routing import greedy, greedy_backtrack, hyperbolic_distance_score


def test_mobius_add_matches_complex_form_in_2d():
    rng = random.Random(0)
    for _ in range(50):
        a = complex(rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6))
        b = complex(rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6))
        expected = (b + a) / (1 + a.conjugate() * b)
        got = _mobius_add(np.array([a.real, a.imag]), np.array([b.real, b.imag]))
        assert got[0] == pytest.approx(expected.real, abs=1e-12)
        assert got[1] == pytest.approx(expected.imag, abs=1e-12)


def test_mobius_translation_is_an_isometry_in_3d():
    rng = np.random.default_rng(1)
    for _ in range(30):
        p, q, z = (0.5 * v / (1 + np.linalg.norm(v)) for v in rng.standard_normal((3, 3)))
        before = poincare_distance(p, q)
        after = poincare_distance(_mobius_add(z, p), _mobius_add(z, q))
        assert after == pytest.approx(before, rel=1e-9)


def test_rotation_and_sphere_code_properties():
    rng = np.random.default_rng(2)
    for dim in (3, 5):
        u, v = rng.standard_normal((2, dim))
        u /= np.linalg.norm(u)
        v /= np.linalg.norm(v)
        r = _rotation_to(u, v)
        assert np.allclose(r @ u, v, atol=1e-12)
        assert np.allclose(r @ r.T, np.eye(dim), atol=1e-12)
    pts = _sphere_points(12, 3, seed=42)
    assert np.allclose(np.linalg.norm(pts, axis=1), 1.0, atol=1e-12)
    gram = pts @ pts.T - np.eye(12) * 2.0
    # repulsion must separate: no two of 12 points-on-a-sphere closer than 30 deg
    assert np.degrees(np.arccos(np.clip(gram.max(), -1, 1))) > 30.0


def test_sphere_codes_beat_equatorial_circle_floor():
    # the separation guard's invariant, checked across fan-outs and dims:
    # min pairwise angle >= 0.9 * (2*pi/k), the circle's equal spacing
    from compass.embedding.sarkar import _min_angle

    for dim in (3, 5):
        for k in (2, 3, 8, 32, 128, 400):
            pts = _sphere_points(k, dim, seed=42)
            assert _min_angle(pts) >= 0.9 * (2 * np.pi / k), f"k={k} dim={dim}"
    # the hub regime that broke repulsion (phase 6a): golden spiral must hold
    for k in (544, 600, 2000):
        pts = _sphere_points(k, 3, seed=42)
        assert _min_angle(pts) >= 0.9 * (2 * np.pi / k), f"k={k} dim=3"
    # CAIDA-scale fan-outs in 5D must use the cheap random path and pass
    pts = _sphere_points(3000, 5, seed=42)
    assert _min_angle(pts) >= 0.9 * (2 * np.pi / 3000)


def test_inside_ball_and_greedy_delivery_on_trees():
    graphs = [nx.star_graph(50), nx.balanced_tree(2, 7)]
    graphs += [nx.random_labeled_tree(100, seed=s) for s in (0, 1, 2)]
    for dim in (3, 4):
        for graph in graphs:
            sub = from_networkx(graph)
            coords = sarkar_nd_coords(sub.adj, dim=dim)
            arr = np.array([coords[v] for v in sub.adj])
            assert arr.shape[1] == dim
            assert np.all(np.linalg.norm(arr, axis=1) < 1.0)
            rng = random.Random(7)
            nodes = list(sub.adj)
            queries = [tuple(rng.sample(nodes, 2)) for _ in range(100)]
            ok = sum(
                greedy(sub.adj, coords, s, t, score=hyperbolic_distance_score).success
                for s, t in queries
            )
            assert ok == len(queries), f"dim={dim} {graph}: {ok}/{len(queries)}"


def test_ideal_polygon_radius_formula():
    from compass.embedding.sarkar import _ideal_polygon_radius

    # ell(3) = 2*atanh(2 - sqrt(3)), the smallest non-degenerate polygon
    assert _ideal_polygon_radius(3) == pytest.approx(2 * np.arctanh(2 - np.sqrt(3)))
    values = [_ideal_polygon_radius(m) for m in (3, 5, 10, 100, 1000)]
    assert all(a < b for a, b in zip(values, values[1:], strict=False))
    # grows like log(m): doubling m adds ~log(2)
    assert _ideal_polygon_radius(2000) - _ideal_polygon_radius(1000) == pytest.approx(
        np.log(2), abs=0.01
    )


def test_adaptive_lengths_deliver_on_trees_and_star():
    # theorem gate for the adaptive variant, plus hub radii scale with fan-out
    star = nx.star_graph(500)
    sub = from_networkx(star)
    coords = sarkar_nd_coords(sub.adj, root=0, dim=3, adaptive=True)
    radii = [2 * np.arctanh(np.linalg.norm(coords[v])) for v in sub.adj if v != 0]
    assert max(radii) < 12.0  # adaptive packs the star far inside the old 30
    for graph in [nx.random_labeled_tree(100, seed=s) for s in (0, 1)]:
        tsub = from_networkx(graph)
        tcoords = sarkar_nd_coords(tsub.adj, dim=3, adaptive=True)
        rng = random.Random(5)
        nodes = list(tsub.adj)
        for s, t in (tuple(rng.sample(nodes, 2)) for _ in range(100)):
            assert greedy(tsub.adj, tcoords, s, t, score=hyperbolic_distance_score).success


def test_ba_graph_high_greedy_success_and_backtrack_complete():
    sub = from_networkx(nx.barabasi_albert_graph(500, 2, seed=42))
    coords = sarkar_nd_coords(sub.adj, dim=3)
    rng = random.Random(11)
    nodes = list(sub.adj)
    queries = [tuple(rng.sample(nodes, 2)) for _ in range(150)]
    ok = bt = 0
    for s, t in queries:
        ok += greedy(sub.adj, coords, s, t, score=hyperbolic_distance_score).success
        bt += greedy_backtrack(sub.adj, coords, s, t, score=hyperbolic_distance_score).success
    assert ok / len(queries) >= 0.9
    assert bt == len(queries)
