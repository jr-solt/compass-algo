"""Dijkstra correctness against the networkx oracle."""

import math
import random

import networkx as nx
import pytest

from compass.graph import from_networkx, toy_geometric_graph
from compass.routing import dijkstra


@pytest.mark.parametrize("seed", [1, 7, 42])
def test_matches_networkx_oracle(seed: int) -> None:
    graph = toy_geometric_graph(n=60, radius=0.22, seed=seed)
    sub = from_networkx(graph)
    rng = random.Random(seed)
    nodes = list(graph.nodes)

    for _ in range(25):
        source, target = rng.sample(nodes, 2)
        result = dijkstra(sub.adj, source, target)
        oracle_cost = nx.dijkstra_path_length(graph, source, target, weight="weight")

        assert result.success
        assert result.cost == pytest.approx(oracle_cost)
        # path is valid: starts/ends correctly, every hop is a real edge,
        # and its edge weights sum to the reported cost
        assert result.path[0] == source and result.path[-1] == target
        hop_sum = 0.0
        for u, v in zip(result.path, result.path[1:], strict=False):
            assert v in sub.adj[u]
            hop_sum += sub.adj[u][v]
        assert hop_sum == pytest.approx(result.cost)
        assert 1 <= result.nodes_explored <= graph.number_of_nodes()


def test_source_equals_target() -> None:
    sub = from_networkx(toy_geometric_graph(seed=1))
    node = next(iter(sub.adj))
    result = dijkstra(sub.adj, node, node)
    assert result.success and result.path == [node] and result.cost == 0.0


def test_unreachable_target_fails_cleanly() -> None:
    adj = {0: {1: 1.0}, 1: {0: 1.0}, 2: {}}  # node 2 is isolated
    result = dijkstra(adj, 0, 2)
    assert not result.success
    assert result.path is None
    assert math.isinf(result.cost)
