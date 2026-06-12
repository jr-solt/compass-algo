"""Weighted Sarkar: reduction to unweighted, metric honesty, tree delivery."""

import random

import networkx as nx
import numpy as np
import pytest

from compass.embedding import sarkar_coords, weighted_sarkar_coords
from compass.geometry.hyperbolic import poincare_distance
from compass.graph import from_networkx
from compass.routing import greedy, hyperbolic_distance_score


def test_uniform_weights_reproduce_unweighted_embedding():
    graph = nx.random_labeled_tree(60, seed=5)
    sub = from_networkx(graph)  # all weights default to 1.0
    base = sarkar_coords(sub.adj)
    weighted = weighted_sarkar_coords(sub.adj)
    for v in sub.adj:
        assert np.allclose(base[v], weighted[v], atol=1e-12)


def test_star_radial_distances_match_scaled_weights():
    adj = {0: {1: 2.0, 2: 4.0, 3: 8.0}}
    for v in (1, 2, 3):
        adj[v] = {0: adj[0][v]}
    coords = weighted_sarkar_coords(adj, root=0)
    factor = 30.0 / 8.0  # heaviest root-to-leaf path spends the budget
    for v in (1, 2, 3):
        d = poincare_distance(coords[0], coords[v])
        # the heaviest leaf sits at the rim of the precision budget, where
        # double precision holds distances only to ~1e-5 relative
        assert d == pytest.approx(adj[0][v] * factor, rel=1e-4)


def test_chain_distances_compose_additively():
    # degree-2 nodes continue straight through, so the chain lies on one
    # geodesic and distances add exactly
    adj = {0: {1: 3.0}, 1: {0: 3.0, 2: 5.0}, 2: {1: 5.0}}
    coords = weighted_sarkar_coords(adj, root=0)
    d01 = poincare_distance(coords[0], coords[1])
    d12 = poincare_distance(coords[1], coords[2])
    d02 = poincare_distance(coords[0], coords[2])
    assert d02 == pytest.approx(d01 + d12, rel=1e-9)
    assert d01 / d12 == pytest.approx(3.0 / 5.0, rel=1e-4)


def test_log_scale_compresses_heavy_tail():
    adj = {0: {1: 1.0, 2: 1000.0}}
    for v in (1, 2):
        adj[v] = {0: adj[0][v]}
    lin = weighted_sarkar_coords(adj, root=0, scale="linear")
    log = weighted_sarkar_coords(adj, root=0, scale="log")

    def ratio(coords):
        return poincare_distance(coords[0], coords[2]) / poincare_distance(coords[0], coords[1])

    assert ratio(lin) == pytest.approx(1000.0, rel=1e-4)
    assert ratio(log) < 15.0


def test_greedy_delivery_on_weighted_random_trees():
    for seed in (0, 1, 2):
        graph = nx.random_labeled_tree(80, seed=seed)
        rng = random.Random(seed)
        for u, v in graph.edges:
            graph.edges[u, v]["weight"] = rng.uniform(1.0, 10.0)
        sub = from_networkx(graph)
        coords = weighted_sarkar_coords(sub.adj)
        nodes = list(sub.adj)
        queries = [tuple(rng.sample(nodes, 2)) for _ in range(150)]
        ok = sum(
            greedy(sub.adj, coords, s, t, score=hyperbolic_distance_score).success
            for s, t in queries
        )
        assert ok == len(queries), f"seed {seed}: {ok}/{len(queries)} delivered"
