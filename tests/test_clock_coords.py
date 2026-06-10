"""Clock coordinates: dial encoding, exact reconstruction, routability."""

import math
import random

import networkx as nx
import numpy as np
import pytest

from compass.embedding import clock_bfs_coords, clock_dial_coords
from compass.geometry.euclidean import angle_diff, bearing
from compass.graph import from_networkx, toy_geometric_graph
from compass.routing import angle_score, greedy, greedy_backtrack


def grid_substrate(side: int = 5, spacing: float = 3.0):
    """Uniform-edge-length grid: the case clock coords should reproduce exactly."""
    graph = nx.grid_2d_graph(side, side)
    graph = nx.convert_node_labels_to_integers(graph, label_attribute="cell")
    for _node, data in graph.nodes(data=True):
        i, j = data["cell"]
        data["pos"] = np.array([i * spacing, j * spacing])
    for u, v in graph.edges:
        graph.edges[u, v]["weight"] = spacing
    return from_networkx(graph)


def test_places_every_node() -> None:
    sub = from_networkx(toy_geometric_graph(n=100, radius=0.15, seed=42))
    coords = clock_bfs_coords(sub.adj, sub.coords, seed=42)
    assert set(coords) == set(sub.adj)


def test_uniform_lengths_reproduce_true_map() -> None:
    # with all edges the same real length, unit-step dead reckoning is the
    # true map up to translation and uniform scale
    sub = grid_substrate(side=5, spacing=3.0)
    coords = clock_bfs_coords(sub.adj, sub.coords, seed=42)
    root = next(n for n in coords if np.allclose(coords[n], 0.0))
    for node in coords:
        expected = (sub.coords[node] - sub.coords[root]) / 3.0
        assert np.allclose(coords[node], expected, atol=1e-9)


def test_local_bearings_preserved_to_bfs_parent() -> None:
    # tree edges carry exact bearings by construction even when lengths vary;
    # check that embedded bearings match true bearings for most adjacent pairs
    sub = from_networkx(toy_geometric_graph(n=100, radius=0.15, seed=7))
    coords = clock_bfs_coords(sub.adj, sub.coords, seed=7)
    errs = [
        angle_diff(bearing(coords[u], coords[v]), bearing(sub.coords[u], sub.coords[v]))
        for u in sub.adj
        for v in sub.adj[u]
        if not np.allclose(coords[u], coords[v])
    ]
    assert np.median(errs) < math.radians(30)


def test_routes_on_clock_coords() -> None:
    graph = toy_geometric_graph(n=100, radius=0.15, seed=42)
    sub = from_networkx(graph)
    coords = clock_bfs_coords(sub.adj, sub.coords, seed=42)
    rng = random.Random(42)
    nodes = list(graph.nodes)

    greedy_ok = backtrack_ok = 0
    for _ in range(40):
        source, target = rng.sample(nodes, 2)
        greedy_ok += greedy(sub.adj, coords, source, target, score=angle_score).success
        backtrack_ok += greedy_backtrack(
            sub.adj, coords, source, target, score=angle_score
        ).success
    assert backtrack_ok == 40  # completeness is coordinate-independent
    assert greedy_ok / 40 >= 0.5


def test_rejects_disconnected_graph() -> None:
    adj = {0: {1: 1.0}, 1: {0: 1.0}, 2: {}}
    coords = {i: np.array([float(i), 0.0]) for i in adj}
    with pytest.raises(ValueError):
        clock_bfs_coords(adj, coords, root=0)
    with pytest.raises(ValueError):
        clock_dial_coords(adj, root=0)


def test_dial_degrees_encode_edge_length() -> None:
    # path 0 -1- 2 with lengths 0, y/2, y read off the dial at 0, 90, 180 deg
    # (clockwise from 12): steps north (0,1), east (1,0), south (0,-1)
    y = 10.0
    adj = {
        0: {1: 1e-12},
        1: {0: 1e-12, 2: 5.0},
        2: {1: 5.0, 3: 10.0},
        3: {2: 10.0},
    }
    pos = clock_dial_coords(adj, root=0, y=y)
    assert np.allclose(pos[0], [0, 0])
    assert np.allclose(pos[1], [0, 1])  # ~0 deg dial -> 12 o'clock
    assert np.allclose(pos[2], [1, 1])  # 90 deg dial -> 3 o'clock
    assert np.allclose(pos[3], [1, 0])  # 180 deg dial -> 6 o'clock


def test_dial_needs_no_geometry() -> None:
    # pure topology + weights: every node placed, unit steps throughout
    sub = from_networkx(toy_geometric_graph(n=100, radius=0.15, seed=42))
    pos = clock_dial_coords(sub.adj, seed=42)
    assert set(pos) == set(sub.adj)
    lengths = {round(float(np.linalg.norm(pos[v] - pos[u])), 9) for u in pos for v in pos}
    assert max(lengths) > 0  # not everything collapsed to one point


def test_dial_uniform_lengths_collapse_to_depth() -> None:
    # uniform edge lengths give every step the same direction: nodes at the
    # same BFS depth share a position -- the cluttering worst case, on record
    sub = grid_substrate(side=4, spacing=2.0)
    pos = clock_dial_coords(sub.adj, root=0)
    distinct = {tuple(np.round(p, 9)) for p in pos.values()}
    assert len(distinct) < len(pos)


def test_dial_log_scale_spreads_short_edges() -> None:
    # a 55-unit edge with y=1025 reads 9.7 deg linear but ~104 deg log
    adj = {0: {1: 55.0}, 1: {0: 55.0}}
    lin = clock_dial_coords(adj, root=0, y=1025.0, scale="linear")
    log = clock_dial_coords(adj, root=0, y=1025.0, scale="log")
    lin_deg = math.degrees(math.atan2(*lin[1][::-1]))  # angle from +x axis
    log_deg = math.degrees(math.atan2(*log[1][::-1]))
    assert 90 - lin_deg < 15  # near 12 o'clock
    assert 90 - log_deg > 90  # swung well past 3 o'clock
    with pytest.raises(ValueError):
        clock_dial_coords(adj, root=0, scale="sqrt")


def test_dial_backtrack_is_complete() -> None:
    # coordinates can be arbitrarily bad; completeness must not depend on them
    graph = toy_geometric_graph(n=100, radius=0.15, seed=42)
    sub = from_networkx(graph)
    pos = clock_dial_coords(sub.adj, seed=42)
    rng = random.Random(42)
    nodes = list(graph.nodes)
    for _ in range(40):
        source, target = rng.sample(nodes, 2)
        assert greedy_backtrack(sub.adj, pos, source, target, score=angle_score).success
