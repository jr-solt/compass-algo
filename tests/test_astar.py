"""A*: optimality under an admissible heuristic, and savings vs Dijkstra."""

import math
import random

import numpy as np
import pytest

from compass.graph import from_networkx, toy_geometric_graph
from compass.routing import astar, dijkstra


@pytest.mark.parametrize("seed", [1, 7, 42])
def test_optimal_and_cheaper_with_true_coordinates(seed: int) -> None:
    # edge weights are Euclidean distances, so straight-line h is admissible:
    # A* must match Dijkstra's cost exactly while settling no more nodes
    graph = toy_geometric_graph(n=100, radius=0.15, seed=seed)
    sub = from_networkx(graph)
    rng = random.Random(seed)
    nodes = list(graph.nodes)

    for _ in range(25):
        source, target = rng.sample(nodes, 2)
        a = astar(sub.adj, sub.coords, source, target)
        d = dijkstra(sub.adj, source, target)
        assert a.success
        assert a.cost == pytest.approx(d.cost)
        assert a.nodes_explored <= d.nodes_explored
        assert a.path[0] == source and a.path[-1] == target
        hop_sum = sum(sub.adj[u][v] for u, v in zip(a.path, a.path[1:], strict=False))
        assert hop_sum == pytest.approx(a.cost)


def test_source_equals_target() -> None:
    sub = from_networkx(toy_geometric_graph(seed=1))
    node = next(iter(sub.adj))
    result = astar(sub.adj, sub.coords, node, node)
    assert result.success and result.path == [node] and result.cost == 0.0


def test_unreachable_target_fails_cleanly() -> None:
    adj = {0: {1: 1.0}, 1: {0: 1.0}, 2: {}}
    coords = {0: np.zeros(2), 1: np.array([1.0, 0.0]), 2: np.array([2.0, 0.0])}
    result = astar(adj, coords, 0, 2)
    assert not result.success
    assert result.path is None
    assert math.isinf(result.cost)
