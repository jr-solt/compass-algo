"""Blasius adaptive embedding: constructions agree, and the tree theorem holds."""

import math
import random

import mpmath as mp
import networkx as nx
import pytest

from compass.embedding.blasius import (
    FLOAT64,
    blasius_disk_mp,
    blasius_polar,
    ideal_polygon_radius,
    mp_backend,
    polar_cosh_distance,
    spanning_tree,
    to_float64,
)
from compass.embedding.sarkar import _ideal_polygon_radius
from compass.graph import from_networkx
from compass.routing import greedy_strict


@pytest.fixture(scope="module")
def ba():
    return from_networkx(nx.barabasi_albert_graph(400, 2, seed=7)).adj


def test_stable_polygon_radius_matches_library_form() -> None:
    for m in (3, 4, 7, 50, 1000, 2181):
        assert ideal_polygon_radius(m) == pytest.approx(_ideal_polygon_radius(m), rel=1e-10)


def test_polar_mp_matches_disk_mp(ba) -> None:
    tree = spanning_tree(ba)
    disk, clamped = blasius_disk_mp(ba, 300, tree)
    polar = blasius_polar(ba, mp_backend(300), tree)
    assert clamped == 0
    with mp.workprec(300):
        for v in ba:
            (r1, t1), (r2, t2) = disk[v], polar[v]
            assert abs(r1 - r2) < mp.mpf(10) ** -60
            if r1 > 1e-30:  # theta is meaningless at the root
                assert abs(mp.sin((t1 - t2) / 2)) < mp.mpf(10) ** -60


def test_polar_float64_close_to_exact(ba) -> None:
    tree = spanning_tree(ba)
    exact = to_float64(blasius_disk_mp(ba, 300, tree)[0])
    f64 = blasius_polar(ba, FLOAT64, tree)
    for v in ba:
        assert f64[v][0] == pytest.approx(exact[v][0], abs=1e-9)
        # displacement in hyperbolic distance, not raw angle
        d = math.acosh(max(1.0, polar_cosh_distance(f64[v], exact[v])))
        assert d < 1e-5


def test_tree_theorem_strict_greedy_delivers(ba) -> None:
    """Greedy embedding of the tree => strict greedy delivers on the graph."""
    coords = to_float64(blasius_disk_mp(ba, 300)[0])
    rng = random.Random(0)
    nodes = list(ba)
    for _ in range(300):
        s, t = rng.sample(nodes, 2)
        assert greedy_strict(ba, coords, s, t, polar_cosh_distance).success
