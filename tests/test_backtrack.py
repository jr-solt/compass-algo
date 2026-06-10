"""Backtracking router: completeness, trap escape, and greedy equivalence."""

import math
import random

import numpy as np
import pytest

from compass.graph import from_networkx, toy_geometric_graph
from compass.routing import dijkstra, greedy, greedy_backtrack

TRAP_COORDS = {
    "S": np.array([0.0, 0.0]),
    "A": np.array([0.5, 0.0]),  # perfectly aligned dead end (plain greedy's downfall)
    "B": np.array([0.0, 1.0]),
    "C": np.array([1.0, 1.0]),
    "T": np.array([2.0, 0.0]),
}
TRAP_ADJ = {
    "S": {"A": 1.0, "B": 1.0},
    "A": {"S": 1.0},
    "B": {"S": 1.0, "C": 1.0},
    "C": {"B": 1.0, "T": 1.0},
    "T": {"C": 1.0},
}


def test_escapes_the_trap_plain_greedy_fails_on() -> None:
    assert not greedy(TRAP_ADJ, TRAP_COORDS, "S", "T").success
    result = greedy_backtrack(TRAP_ADJ, TRAP_COORDS, "S", "T")
    assert result.success
    assert result.path == ["S", "B", "C", "T"]  # dead-end detour removed from path
    assert result.backtracks >= 1
    assert result.nodes_explored == 5  # ... but A still counts as explored


def test_complete_on_connected_graph() -> None:
    # on a connected graph every query must succeed (DFS completeness)
    graph = toy_geometric_graph(n=60, radius=0.22, seed=7)
    sub = from_networkx(graph)
    rng = random.Random(7)
    nodes = list(graph.nodes)

    for _ in range(40):
        source, target = rng.sample(nodes, 2)
        result = greedy_backtrack(sub.adj, sub.coords, source, target)
        assert result.success
        assert result.path[0] == source and result.path[-1] == target
        hop_sum = 0.0
        for u, v in zip(result.path, result.path[1:], strict=False):
            assert v in sub.adj[u]
            hop_sum += sub.adj[u][v]
        assert hop_sum == pytest.approx(result.cost)
        assert result.cost >= dijkstra(sub.adj, source, target).cost - 1e-9


def test_matches_plain_greedy_when_greedy_succeeds() -> None:
    # identical neighbor choices, so when greedy never gets stuck the
    # backtracking variant must walk the exact same path with 0 backtracks
    graph = toy_geometric_graph(n=60, radius=0.22, seed=42)
    sub = from_networkx(graph)
    rng = random.Random(42)
    nodes = list(graph.nodes)

    checked = 0
    for _ in range(40):
        source, target = rng.sample(nodes, 2)
        gr = greedy(sub.adj, sub.coords, source, target)
        if not gr.success:
            continue
        bt = greedy_backtrack(sub.adj, sub.coords, source, target)
        assert bt.path == gr.path
        assert bt.backtracks == 0
        checked += 1
    assert checked > 0


def test_unreachable_target_exhausts_and_fails() -> None:
    adj = {0: {1: 1.0}, 1: {0: 1.0}, 2: {}}
    coords = {0: np.zeros(2), 1: np.array([1.0, 0.0]), 2: np.array([2.0, 0.0])}
    result = greedy_backtrack(adj, coords, 0, 2)
    assert not result.success
    assert result.path is None
    assert math.isinf(result.cost)
    assert result.nodes_explored == 2  # explored everything reachable before giving up
