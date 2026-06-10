"""Layout embeddings: determinism, completeness, and routability."""

import random

import numpy as np

from compass.embedding import kamada_kawai_coords, spring_coords
from compass.graph import from_networkx, toy_geometric_graph
from compass.routing import coords_diameter, distance_score, greedy


def test_layouts_cover_all_nodes_in_2d() -> None:
    graph = toy_geometric_graph(n=40, radius=0.25, seed=3)
    for coords in (kamada_kawai_coords(graph), spring_coords(graph, seed=3)):
        assert set(coords) == set(graph.nodes)
        assert all(c.shape == (2,) for c in coords.values())


def test_spring_is_deterministic_with_seed() -> None:
    graph = toy_geometric_graph(n=40, radius=0.25, seed=3)
    a = spring_coords(graph, seed=3)
    b = spring_coords(graph, seed=3)
    assert all(np.allclose(a[n], b[n]) for n in graph.nodes)


def test_coords_diameter() -> None:
    coords = {0: np.array([0.0, 0.0]), 1: np.array([3.0, 4.0]), 2: np.array([1.0, 1.0])}
    assert coords_diameter(coords) == 5.0


def test_greedy_routes_on_layout_coordinates() -> None:
    # layout coordinates are distorted but must remain routable: greedy
    # should still succeed on a meaningful share of dense-graph queries
    graph = toy_geometric_graph(n=60, radius=0.22, seed=42)
    sub = from_networkx(graph)
    coords = kamada_kawai_coords(graph)
    rng = random.Random(42)
    nodes = list(graph.nodes)
    successes = sum(
        greedy(sub.adj, coords, *rng.sample(nodes, 2), score=distance_score).success
        for _ in range(30)
    )
    assert successes / 30 >= 0.5
