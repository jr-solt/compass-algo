"""Greedy angle routing: validity, stretch vs Dijkstra, and the local-minimum trap."""

import math
import random

import numpy as np
import pytest

from compass.geometry.euclidean import angle_diff
from compass.graph import from_networkx, toy_geometric_graph
from compass.routing import angle_score, dijkstra, distance_score, greedy


def test_angle_diff_wraps_correctly() -> None:
    assert angle_diff(0.0, 0.0) == 0.0
    assert angle_diff(math.pi, -math.pi) == pytest.approx(0.0)  # same direction
    assert angle_diff(0.0, math.pi) == pytest.approx(math.pi)  # opposite
    assert angle_diff(3.0, -3.0) == pytest.approx(math.tau - 6.0)  # wraps past pi


@pytest.mark.parametrize("score", [angle_score, distance_score])
def test_successful_routes_are_valid_and_never_beat_dijkstra(score) -> None:
    graph = toy_geometric_graph(n=60, radius=0.22, seed=42)
    sub = from_networkx(graph)
    rng = random.Random(42)
    nodes = list(graph.nodes)

    successes = 0
    for _ in range(40):
        source, target = rng.sample(nodes, 2)
        result = greedy(sub.adj, sub.coords, source, target, score=score)
        if not result.success:
            continue
        successes += 1
        assert result.path[0] == source and result.path[-1] == target
        hop_sum = 0.0
        for u, v in zip(result.path, result.path[1:], strict=False):
            assert v in sub.adj[u]
            hop_sum += sub.adj[u][v]
        assert hop_sum == pytest.approx(result.cost)
        # greedy can match but never beat the optimal cost
        optimal = dijkstra(sub.adj, source, target).cost
        assert result.cost >= optimal - 1e-9
        # no revisits: explored equals path length
        assert result.nodes_explored == len(result.path) == len(set(result.path))

    # with true geometric coordinates greedy should succeed most of the time
    assert successes / 40 >= 0.5


def test_local_minimum_trap_fails_without_retreating() -> None:
    # A is perfectly aligned with the target but is a dead end; the real
    # route goes "the wrong way" via B. Pure greedy must fail, not loop.
    coords = {
        "S": np.array([0.0, 0.0]),
        "A": np.array([0.5, 0.0]),  # bearing 0 to target: greedy's pick
        "B": np.array([0.0, 1.0]),  # bearing 90 degrees: ignored
        "C": np.array([1.0, 1.0]),
        "T": np.array([2.0, 0.0]),
    }
    adj = {
        "S": {"A": 1.0, "B": 1.0},
        "A": {"S": 1.0},
        "B": {"S": 1.0, "C": 1.0},
        "C": {"B": 1.0, "T": 1.0},
        "T": {"C": 1.0},
    }
    result = greedy(adj, coords, "S", "T")
    assert not result.success
    assert result.path == ["S", "A"]  # walked into the trap and gave up
    # sanity: the graph does contain a route, so the failure is greedy's fault
    assert dijkstra(adj, "S", "T").success


def test_source_equals_target() -> None:
    sub = from_networkx(toy_geometric_graph(seed=1))
    node = next(iter(sub.adj))
    result = greedy(sub.adj, sub.coords, node, node)
    assert result.success and result.path == [node] and result.cost == 0.0
