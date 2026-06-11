"""Bidirectional greedy: stitching correctness, directed handling, dominance."""

import random

import numpy as np
import pytest

from compass.graph import from_networkx, toy_geometric_graph
from compass.routing import (
    distance_score,
    greedy,
    greedy_bidirectional,
    reverse_adjacency,
)


def assert_valid_route(adj, result, source, target):
    """The stitched path must be forward-traversable with matching cost."""
    assert result.success
    assert result.path[0] == source
    assert result.path[-1] == target
    assert len(set(result.path)) == len(result.path), "stitched path repeats a node"
    cost = 0.0
    for u, v in zip(result.path, result.path[1:], strict=False):
        assert v in adj[u], f"stitched path uses missing edge {u}->{v}"
        cost += adj[u][v]
    assert result.cost == pytest.approx(cost)


def test_reverse_adjacency_directed():
    adj = {0: {1: 2.0}, 1: {2: 3.0}, 2: {}}
    radj = reverse_adjacency(adj)
    assert radj == {0: {}, 1: {0: 2.0}, 2: {1: 3.0}}


def test_source_equals_target():
    adj = {0: {1: 1.0}, 1: {0: 1.0}}
    coords = {0: np.array([0.0, 0.0]), 1: np.array([1.0, 0.0])}
    r = greedy_bidirectional(adj, coords, 0, 0)
    assert r.success and r.path == [0] and r.cost == 0.0


def test_meet_in_middle_on_directed_line():
    # one-way line 0->1->2->3->4: walkers must meet mid-line and the
    # stitched route must still be a valid forward path
    n = 5
    adj = {i: {} for i in range(n)}
    for i in range(n - 1):
        adj[i][i + 1] = 1.0
    coords = {i: np.array([float(i), 0.0]) for i in range(n)}
    r = greedy_bidirectional(adj, coords, 0, n - 1, score=distance_score)
    assert_valid_route(adj, r, 0, n - 1)
    assert r.path == list(range(n))
    assert r.cost == pytest.approx(n - 1)


def test_backward_walker_rescues_forward_trap():
    # forward greedy from 0 jumps to the dead-end decoy 9 sitting next to
    # the target and fails; the backward walker starting at the target
    # walks the one-way detour in reverse and meets the forward trace
    adj = {
        0: {9: 1.0, 1: 1.0},
        1: {2: 1.0},
        2: {3: 1.0},
        3: {},
        9: {},
    }
    coords = {
        0: np.array([0.0, 0.0]),
        1: np.array([0.0, 5.0]),  # detour: looks bad, works
        2: np.array([3.0, 5.0]),
        3: np.array([3.0, 0.0]),  # target
        9: np.array([2.5, 0.0]),  # decoy: looks great, dead end
    }
    assert not greedy(adj, coords, 0, 3, score=distance_score).success
    r = greedy_bidirectional(adj, coords, 0, 3, score=distance_score)
    assert_valid_route(adj, r, 0, 3)
    assert r.path == [0, 1, 2, 3]


def test_failure_when_no_route_exists():
    adj = {0: {1: 1.0}, 1: {}, 2: {}}
    coords = {i: np.array([float(i), 0.0]) for i in range(3)}
    r = greedy_bidirectional(adj, coords, 0, 2, score=distance_score)
    assert not r.success


def test_dominates_unidirectional_on_toy_graph():
    sub = from_networkx(toy_geometric_graph(n=120, radius=0.18, seed=7))
    radj = reverse_adjacency(sub.adj)
    rng = random.Random(0)
    nodes = list(sub.adj)
    queries = [tuple(rng.sample(nodes, 2)) for _ in range(100)]

    uni = bi = 0
    for s, t in queries:
        if greedy(sub.adj, sub.coords, s, t, score=distance_score).success:
            uni += 1
        r = greedy_bidirectional(sub.adj, sub.coords, s, t, score=distance_score, radj=radj)
        if r.success:
            bi += 1
            assert_valid_route(sub.adj, r, s, t)
    assert bi >= uni
