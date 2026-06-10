"""Clock-blended score: dial calibration, corner equivalences, diameter estimate."""

import random

import networkx as nx
import numpy as np
import pytest

from compass.graph import from_networkx, toy_geometric_graph
from compass.routing import (
    angle_score,
    approx_diameter,
    clock_score,
    distance_score,
    greedy,
)


def test_dial_endpoints() -> None:
    y = 2.0
    for scale in ("linear", "log"):
        score = clock_score(alpha=1.0, beta=0.0, y=y, scale=scale)
        origin = np.zeros(2)
        # neighbor placed exactly on the target: dial reads 0 degrees
        assert score(origin, np.array([1.0, 1.0]), np.array([1.0, 1.0])) == pytest.approx(0.0)
        # neighbor y away from target: dial reads 180; beyond y it clamps
        assert score(origin, np.array([y, 0.0]), origin) == pytest.approx(180.0)
        assert score(origin, np.array([3 * y, 0.0]), origin) == pytest.approx(180.0)


def test_rejects_unknown_scale() -> None:
    with pytest.raises(ValueError):
        clock_score(1.0, 1.0, y=1.0, scale="cubic")


@pytest.mark.parametrize("scale", ["linear", "log"])
def test_corners_recover_existing_scores(scale: str) -> None:
    # alpha=0 must route exactly like angle_score, beta=0 like distance_score:
    # the dial is a monotone rescaling, so pure rankings are unchanged
    graph = toy_geometric_graph(n=100, radius=0.15, seed=7)
    sub = from_networkx(graph)
    y = approx_diameter(sub.adj)
    rng = random.Random(7)
    nodes = list(graph.nodes)

    angle_corner = clock_score(alpha=0.0, beta=1.0, y=y, scale=scale)
    dial_corner = clock_score(alpha=1.0, beta=0.0, y=y, scale=scale)

    for _ in range(20):
        source, target = rng.sample(nodes, 2)
        a = greedy(sub.adj, sub.coords, source, target, score=angle_corner)
        b = greedy(sub.adj, sub.coords, source, target, score=angle_score)
        assert a.path == b.path and a.success == b.success
        c = greedy(sub.adj, sub.coords, source, target, score=dial_corner)
        d = greedy(sub.adj, sub.coords, source, target, score=distance_score)
        assert c.path == d.path and c.success == d.success


def test_approx_diameter_exact_on_path_graph() -> None:
    # a weighted path graph's diameter is the sum of its edge weights
    adj = {0: {1: 2.0}, 1: {0: 2.0, 2: 3.0}, 2: {1: 3.0, 3: 1.5}, 3: {2: 1.5}}
    assert approx_diameter(adj) == pytest.approx(6.5)


def test_approx_diameter_bounds_on_toy_graph() -> None:
    graph = toy_geometric_graph(n=60, radius=0.22, seed=42)
    sub = from_networkx(graph)
    true_diam = max(
        max(lengths.values())
        for _, lengths in nx.all_pairs_dijkstra_path_length(graph, weight="weight")
    )
    estimate = approx_diameter(sub.adj)
    # double sweep is a lower bound, never worse than half the true diameter
    assert true_diam / 2 <= estimate <= true_diam + 1e-9
