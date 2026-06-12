"""BC spanning trees and embedding a supplied tree."""

import random

import networkx as nx
import numpy as np

from compass.embedding import sarkar_nd_coords
from compass.graph import bc_bfs_tree, bc_spanning_tree, from_networkx
from compass.routing import greedy, hyperbolic_distance_score


def assert_spanning_tree(tree, adj):
    n_edges = sum(len(nbrs) for nbrs in tree.values()) // 2
    assert set(tree) == set(adj)
    assert n_edges == len(adj) - 1
    for u, nbrs in tree.items():
        for v in nbrs:
            assert v in adj[u], f"tree edge {u}-{v} not a graph edge"
    assert nx.is_connected(nx.Graph((u, v) for u, nbrs in tree.items() for v in nbrs))


def test_bc_tree_is_a_spanning_tree_of_graph_edges():
    sub = from_networkx(nx.barabasi_albert_graph(300, 2, seed=1))
    assert_spanning_tree(bc_spanning_tree(sub.adj, k_samples=64, seed=1), sub.adj)


def test_bc_bfs_tree_spans_and_preserves_bfs_depth():
    # bc_bfs_tree's root rule is the same double sweep as _approx_center,
    # so every node's tree depth must equal its graph BFS depth from there
    from compass.embedding.sarkar import _approx_center

    sub = from_networkx(nx.barabasi_albert_graph(300, 2, seed=1))
    tree = bc_bfs_tree(sub.adj, k_samples=64, seed=1)
    assert_spanning_tree(tree, sub.adj)
    root = _approx_center(sub.adj)
    tree_g = nx.Graph((u, v) for u, nbrs in tree.items() for v in nbrs)
    graph_g = nx.Graph((u, v) for u, nbrs in sub.adj.items() for v in nbrs)
    td = nx.single_source_shortest_path_length(tree_g, root)
    gd = nx.single_source_shortest_path_length(graph_g, root)
    assert td == gd


def test_embedding_a_supplied_tree_routes_the_full_graph():
    # cycle C12 with a path spanning tree: the embedding must follow the
    # given tree and greedy (with the closing edge as shortcut) delivers
    n = 12
    adj = {i: {(i - 1) % n: 1.0, (i + 1) % n: 1.0} for i in range(n)}
    path_tree = {i: {} for i in range(n)}
    for i in range(n - 1):
        path_tree[i][i + 1] = 1.0
        path_tree[i + 1][i] = 1.0
    coords = sarkar_nd_coords(adj, dim=3, tree_adj=path_tree)
    assert len(coords) == n
    assert np.all([np.linalg.norm(coords[v]) < 1.0 for v in adj])
    for s in range(n):
        for t in range(n):
            if s != t:
                assert greedy(adj, coords, s, t, score=hyperbolic_distance_score).success


def test_bc_tree_embedding_delivers_on_ba_graph():
    sub = from_networkx(nx.barabasi_albert_graph(500, 2, seed=42))
    tree = bc_spanning_tree(sub.adj, k_samples=64, seed=42)
    coords = sarkar_nd_coords(sub.adj, dim=3, tree_adj=tree)
    rng = random.Random(3)
    nodes = list(sub.adj)
    queries = [tuple(rng.sample(nodes, 2)) for _ in range(150)]
    ok = sum(
        greedy(sub.adj, coords, s, t, score=hyperbolic_distance_score).success
        for s, t in queries
    )
    assert ok / len(queries) >= 0.95
