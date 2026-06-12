"""Reciprocal-preferring BFS spanning trees for directed graphs."""

import networkx as nx

from compass.graph import reciprocal_bfs_tree


def one_way_tree_edges(tree, adj):
    return sum(
        1
        for u, nbrs in tree.items()
        for v in nbrs
        if u < v and not (v in adj[u] and u in adj[v])
    )


def assert_directed_spanning_tree(tree, adj):
    n_edges = sum(len(nbrs) for nbrs in tree.values()) // 2
    assert set(tree) == set(adj)
    assert n_edges == len(adj) - 1
    for u, nbrs in tree.items():
        for v in nbrs:
            assert v in adj[u] or u in adj[v], f"tree edge {u}-{v} not a graph edge"
    assert nx.is_connected(nx.Graph((u, v) for u, nbrs in tree.items() for v in nbrs))


def test_spans_fully_reciprocal_graph():
    g = nx.barabasi_albert_graph(300, 2, seed=1)
    adj = {v: {u: 1.0 for u in g[v]} for v in g.nodes}
    tree = reciprocal_bfs_tree(adj)
    assert_directed_spanning_tree(tree, adj)
    assert one_way_tree_edges(tree, adj) == 0


def test_prefers_reciprocal_parents_over_one_way():
    # directed ring 0->1->...->n-1->0 plus reciprocal chords i<->i+2:
    # every even node has both a one-way and a two-way depth-minimal
    # parent available; preferring reciprocity must pick the two-way one
    n = 20
    adj = {i: {(i + 1) % n: 1.0} for i in range(n)}
    for i in range(0, n, 2):
        adj[i][(i + 2) % n] = 1.0
        adj[(i + 2) % n][i] = 1.0
    blind = reciprocal_bfs_tree(adj, prefer_reciprocal=False)
    pref = reciprocal_bfs_tree(adj)
    assert_directed_spanning_tree(blind, adj)
    assert_directed_spanning_tree(pref, adj)
    assert one_way_tree_edges(pref, adj) <= one_way_tree_edges(blind, adj)
    # odd nodes are only reachable by one-way ring edges, so some remain
    assert one_way_tree_edges(pref, adj) > 0


def test_depths_match_undirected_bfs_and_are_identical_across_variants():
    g = nx.powerlaw_cluster_graph(200, 2, 0.3, seed=2)
    # orient a third of the edges one-way to make direction matter
    adj: dict = {v: {} for v in g.nodes}
    for i, (u, v) in enumerate(g.edges):
        adj[u][v] = 1.0
        if i % 3:
            adj[v][u] = 1.0
    blind = reciprocal_bfs_tree(adj, prefer_reciprocal=False)
    pref = reciprocal_bfs_tree(adj)
    und = nx.Graph(g.edges)

    def preserving_roots(tree):
        # roots from which every tree depth equals the undirected BFS depth
        tg = nx.Graph((u, v) for u, nbrs in tree.items() for v in nbrs)
        return {
            r
            for r in tree
            if nx.single_source_shortest_path_length(tg, r)
            == nx.single_source_shortest_path_length(und, r)
        }

    rb, rp = preserving_roots(blind), preserving_roots(pref)
    assert rb and rp, "tree is not depth-preserving from any root"
    # both variants use the same double-sweep root rule
    assert rb & rp
