"""Landmark MDS: landmark selection, distance fidelity, routability."""

import random

import numpy as np
import pytest

from compass.embedding import landmark_mds_coords, select_landmarks
from compass.graph import from_networkx, toy_geometric_graph
from compass.routing import distance_score, greedy, greedy_backtrack, single_source_distances


def test_select_landmarks_distinct_and_spread() -> None:
    sub = from_networkx(toy_geometric_graph(n=60, radius=0.22, seed=42))
    landmarks, dist_maps = select_landmarks(sub.adj, k=8, seed=42)
    assert len(set(landmarks)) == 8
    assert set(dist_maps) == set(landmarks)


def test_embedding_distances_track_graph_distances() -> None:
    # the whole point of landmark MDS: embedding distance should correlate
    # strongly with graph distance, as KK's does
    sub = from_networkx(toy_geometric_graph(n=100, radius=0.15, seed=7))
    coords = landmark_mds_coords(sub.adj, k=16, seed=7)
    rng = random.Random(7)
    nodes = list(sub.adj)

    graph_d, embed_d = [], []
    for _ in range(20):
        source = rng.choice(nodes)
        dist = single_source_distances(sub.adj, source)
        for target in rng.sample(nodes, 10):
            if target != source:
                graph_d.append(dist[target])
                embed_d.append(float(np.linalg.norm(coords[target] - coords[source])))
    r = np.corrcoef(graph_d, embed_d)[0, 1]
    assert r > 0.9


def test_routes_well_on_landmark_coords() -> None:
    graph = toy_geometric_graph(n=100, radius=0.15, seed=42)
    sub = from_networkx(graph)
    coords = landmark_mds_coords(sub.adj, k=16, seed=42)
    rng = random.Random(42)
    nodes = list(graph.nodes)

    greedy_ok = backtrack_ok = 0
    for _ in range(40):
        source, target = rng.sample(nodes, 2)
        greedy_ok += greedy(sub.adj, coords, source, target, score=distance_score).success
        backtrack_ok += greedy_backtrack(
            sub.adj, coords, source, target, score=distance_score
        ).success
    assert backtrack_ok == 40  # completeness is coordinate-independent
    assert greedy_ok / 40 >= 0.8  # should approach KK-like quality


def test_rejects_too_few_landmarks() -> None:
    sub = from_networkx(toy_geometric_graph(seed=1))
    with pytest.raises(ValueError):
        landmark_mds_coords(sub.adj, k=2)
