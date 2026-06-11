"""Sarkar embedding: the tree-delivery theorem is the test (Phase 4 tier 1)."""

import random

import networkx as nx
import numpy as np

from compass.embedding import sarkar_coords
from compass.graph import from_networkx, hyperbolic_geometric_graph
from compass.routing import greedy, greedy_backtrack, hyperbolic_distance_score


def all_pairs_greedy_success(adj: dict, coords: dict, n_queries: int, seed: int) -> float:
    rng = random.Random(seed)
    nodes = list(adj)
    ok = 0
    for _ in range(n_queries):
        s, t = rng.sample(nodes, 2)
        ok += greedy(adj, coords, s, t, score=hyperbolic_distance_score).success
    return ok / n_queries


def test_all_nodes_inside_disk() -> None:
    graph = nx.barabasi_albert_graph(300, 2, seed=42)
    coords = sarkar_coords(from_networkx(graph).adj)
    radii = [float(np.linalg.norm(p)) for p in coords.values()]
    assert len(coords) == 300
    assert max(radii) < 1.0


def test_greedy_is_perfect_on_star() -> None:
    # high fan-out, depth 1: pure child-separation test
    sub = from_networkx(nx.star_graph(50))
    coords = sarkar_coords(sub.adj)
    assert all_pairs_greedy_success(sub.adj, coords, 100, seed=1) == 1.0


def test_greedy_is_perfect_on_balanced_tree() -> None:
    # depth 7 binary tree: pure depth/precision test (Sarkar's theorem)
    sub = from_networkx(nx.balanced_tree(2, 7))
    coords = sarkar_coords(sub.adj)
    assert all_pairs_greedy_success(sub.adj, coords, 200, seed=2) == 1.0


def test_greedy_is_perfect_on_random_trees() -> None:
    for seed in (1, 2, 3):
        sub = from_networkx(nx.random_labeled_tree(100, seed=seed))
        coords = sarkar_coords(sub.adj)
        assert all_pairs_greedy_success(sub.adj, coords, 200, seed=seed) == 1.0


def test_routes_well_on_scale_free_graph() -> None:
    # non-tree edges are shortcuts; tree delivery still backs greedy up
    sub = from_networkx(nx.barabasi_albert_graph(500, 2, seed=42))
    coords = sarkar_coords(sub.adj)
    assert all_pairs_greedy_success(sub.adj, coords, 200, seed=3) >= 0.9
    rng = random.Random(4)
    nodes = list(sub.adj)
    for _ in range(50):
        s, t = rng.sample(nodes, 2)
        assert greedy_backtrack(sub.adj, coords, s, t, score=hyperbolic_distance_score).success


def test_pso_generator_properties() -> None:
    graph = hyperbolic_geometric_graph(n=500, gamma=2.5, avg_degree=6.0, seed=42)
    degrees = [d for _, d in graph.degree]
    mean_degree = sum(degrees) / len(degrees)
    assert 3.0 < mean_degree < 12.0  # bisection landed near the target
    assert max(degrees) > 5 * mean_degree  # heavy tail
    radii = [float(np.linalg.norm(p)) for _, p in graph.nodes(data="pos")]
    assert max(radii) < 1.0  # ground truth lives in the Poincare disk
