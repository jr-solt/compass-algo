"""Stacked coordinates: normalization, weights, and n-D angle scoring."""

import math
import random

import numpy as np
import pytest

from compass.embedding import clock_dial_coords, stack_coords
from compass.geometry.euclidean import angle_diff, bearing
from compass.graph import from_networkx, toy_geometric_graph
from compass.routing import angle_score, greedy_backtrack


def rms_spread(pts: np.ndarray) -> float:
    centered = pts - pts.mean(axis=0)
    return float(np.sqrt((centered**2).sum(axis=1).mean()))


def test_blocks_normalized_to_equal_spread() -> None:
    # meters vs unit steps: after stacking both blocks have RMS spread 1
    sub = from_networkx(toy_geometric_graph(n=100, radius=0.15, seed=42))
    geo = {n: p * 5000.0 for n, p in sub.coords.items()}  # fake meters
    dial = clock_dial_coords(sub.adj, seed=42)
    stacked = stack_coords([geo, dial])
    pts = np.stack([stacked[n] for n in sub.adj])
    assert pts.shape[1] == 4
    assert math.isclose(rms_spread(pts[:, :2]), 1.0, rel_tol=1e-9)
    assert math.isclose(rms_spread(pts[:, 2:]), 1.0, rel_tol=1e-9)


def test_weights_scale_blocks() -> None:
    sub = from_networkx(toy_geometric_graph(n=50, radius=0.25, seed=1))
    dial = clock_dial_coords(sub.adj, seed=1)
    stacked = stack_coords([sub.coords, dial], weights=[3.0, 1.0])
    pts = np.stack([stacked[n] for n in sub.adj])
    assert math.isclose(rms_spread(pts[:, :2]) / rms_spread(pts[:, 2:]), 3.0, rel_tol=1e-9)


def test_rejects_mismatched_nodes_and_zero_spread() -> None:
    a = {0: np.zeros(2), 1: np.ones(2)}
    with pytest.raises(ValueError):
        stack_coords([a, {0: np.zeros(2)}])
    with pytest.raises(ValueError):
        stack_coords([a, {0: np.ones(2), 1: np.ones(2)}])  # zero spread
    with pytest.raises(ValueError):
        stack_coords([])


def test_angle_score_matches_bearing_formulation_in_2d() -> None:
    rng = random.Random(42)
    for _ in range(200):
        c, n, t = (np.array([rng.uniform(-5, 5), rng.uniform(-5, 5)]) for _ in range(3))
        expected = angle_diff(bearing(c, n), bearing(c, t))
        assert math.isclose(angle_score(c, n, t), expected, abs_tol=1e-9)


def test_angle_score_invariant_under_block_duplication() -> None:
    # stacking a space with itself must not change any angle comparison
    rng = random.Random(7)
    for _ in range(100):
        c, n, t = (np.array([rng.uniform(-5, 5), rng.uniform(-5, 5)]) for _ in range(3))
        c4, n4, t4 = np.tile(c, 2), np.tile(n, 2), np.tile(t, 2)
        assert math.isclose(angle_score(c4, n4, t4), angle_score(c, n, t), abs_tol=1e-9)


def test_backtrack_complete_on_stacked_coords() -> None:
    graph = toy_geometric_graph(n=100, radius=0.15, seed=42)
    sub = from_networkx(graph)
    stacked = stack_coords([sub.coords, clock_dial_coords(sub.adj, seed=42)])
    rng = random.Random(42)
    nodes = list(graph.nodes)
    for _ in range(30):
        source, target = rng.sample(nodes, 2)
        assert greedy_backtrack(sub.adj, stacked, source, target, score=angle_score).success
