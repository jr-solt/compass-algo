"""Shared graph substrate.

Every routing algorithm in :mod:`compass.routing` consumes this one
representation, so explored-node counts are implementation-independent:

- ``adj``: dict mapping node id -> dict of neighbor id -> edge weight (float)
- ``coords``: dict mapping node id -> numpy array of coordinates
  (Euclidean ``(x, z)`` or Poincare-disk, depending on the embedding)

Builders here convert from networkx graphs and from frozen GraphML files
in ``data/`` (produced by ``experiments/fetch_data.py``).
"""

from dataclasses import dataclass, field

import networkx as nx
import numpy as np


@dataclass
class Substrate:
    """The single graph representation all routers operate on."""

    adj: dict[int, dict[int, float]]
    coords: dict[int, np.ndarray] = field(default_factory=dict)


def from_networkx(graph: nx.Graph, weight: str = "weight") -> Substrate:
    """Convert a (possibly directed) networkx graph to the shared substrate.

    Node positions are taken from the ``pos`` node attribute when present.
    Missing edge weights default to 1.0.
    """
    adj: dict[int, dict[int, float]] = {node: {} for node in graph.nodes}
    for u, v, data in graph.edges(data=True):
        w = float(data.get(weight, 1.0))
        adj[u][v] = w
        if not graph.is_directed():
            adj[v][u] = w
    coords = {
        node: np.asarray(pos, dtype=float)
        for node, pos in graph.nodes(data="pos")
        if pos is not None
    }
    return Substrate(adj=adj, coords=coords)


def from_osm_graphml(path) -> Substrate:
    """Load a frozen OSMnx GraphML file into the shared substrate.

    Keeps the largest strongly connected component (so every query is
    answerable on the directed road graph), projects to a metric CRS so
    coordinates are in meters, uses edge ``length`` as weight, and collapses
    parallel edges to the shortest. Imported lazily: osmnx is heavy.
    """
    import osmnx as ox

    graph = ox.load_graphml(path)
    largest = max(nx.strongly_connected_components(graph), key=len)
    graph = ox.project_graph(graph.subgraph(largest).copy())

    adj: dict = {node: {} for node in graph.nodes}
    for u, v, data in graph.edges(data=True):
        w = float(data["length"])
        if v not in adj[u] or w < adj[u][v]:
            adj[u][v] = w
    coords = {
        node: np.array([data["x"], data["y"]], dtype=float)
        for node, data in graph.nodes(data=True)
    }
    return Substrate(adj=adj, coords=coords)


def hyperbolic_geometric_graph(
    n: int = 2000,
    gamma: float = 2.5,
    avg_degree: float = 6.0,
    seed: int = 42,
) -> nx.Graph:
    """Scale-free graph with ground-truth hyperbolic coordinates (Krioukov et al.).

    Nodes are sprinkled in a hyperbolic disk of radius R (angles uniform,
    radii with density ~ e^{alpha r}, alpha = (gamma-1)/2) and connected
    when their hyperbolic distance is below R. This yields a power-law
    degree distribution with exponent ``gamma`` plus strong clustering --
    and every node carries its true Poincare-disk position in ``pos``,
    the scale-free analog of Athens' projected coordinates. R is found by
    bisection so the realized mean degree matches ``avg_degree``.
    Largest connected component only; edge weight 1 (hop metric).
    """
    rng = np.random.default_rng(seed)
    alpha = (gamma - 1.0) / 2.0
    theta = rng.uniform(0.0, 2.0 * np.pi, n)
    u = rng.uniform(0.0, 1.0, n)

    def build(disk_r: float) -> np.ndarray:
        # inverse CDF of the radial density on [0, disk_r]
        r = np.arccosh(1.0 + u * (np.cosh(alpha * disk_r) - 1.0)) / alpha
        # pairwise hyperbolic distances in native polar coordinates
        dtheta = np.pi - np.abs(np.pi - np.abs(theta[:, None] - theta[None, :]))
        cosh_d = np.cosh(r[:, None]) * np.cosh(r[None, :]) - np.sinh(r[:, None]) * np.sinh(
            r[None, :]
        ) * np.cos(dtheta)
        d = np.arccosh(np.maximum(cosh_d, 1.0))
        connected = d < disk_r
        np.fill_diagonal(connected, False)
        return r, connected

    lo, hi = 1.0, 4.0 * np.log(n)
    for _ in range(30):
        mid = (lo + hi) / 2.0
        r, connected = build(mid)
        if connected.sum() / n > avg_degree:
            lo = mid  # disk too small -> too dense; grow it
        else:
            hi = mid
    r, connected = build((lo + hi) / 2.0)

    graph = nx.from_numpy_array(connected.astype(int))
    euclid = np.tanh(r / 2.0)  # native radius -> Poincare-disk radius
    for node in graph.nodes:
        graph.nodes[node]["pos"] = np.array(
            [euclid[node] * np.cos(theta[node]), euclid[node] * np.sin(theta[node])]
        )
    largest = max(nx.connected_components(graph), key=len)
    return graph.subgraph(largest).copy()


def toy_geometric_graph(n: int = 50, radius: float = 0.25, seed: int = 42) -> nx.Graph:
    """Connected random geometric graph with Euclidean edge weights.

    Nodes get a ``pos`` attribute in the unit square; each edge weight is the
    Euclidean distance between its endpoints, so geometry reflects cost.
    Only the largest connected component is returned.
    """
    graph = nx.random_geometric_graph(n, radius, seed=seed)
    largest = max(nx.connected_components(graph), key=len)
    graph = graph.subgraph(largest).copy()
    for u, v in graph.edges:
        pu = np.asarray(graph.nodes[u]["pos"])
        pv = np.asarray(graph.nodes[v]["pos"])
        graph.edges[u, v]["weight"] = float(np.linalg.norm(pu - pv))
    return graph


def _edge_betweenness(adj: dict, k_samples: int, seed: int) -> tuple[nx.Graph, dict]:
    """Undirected nx view of ``adj`` plus approximate edge betweenness."""
    graph = nx.Graph()
    graph.add_nodes_from(adj)
    for u, nbrs in adj.items():
        for v, w in nbrs.items():
            graph.add_edge(u, v, weight=w)
    k = min(k_samples, graph.number_of_nodes())
    bc = nx.edge_betweenness_centrality(graph, k=k, seed=seed, weight=None)
    return graph, bc


def bc_spanning_tree(adj: dict, k_samples: int = 256, seed: int = 42) -> dict:
    """Maximum spanning tree under approximate edge betweenness centrality.

    The spanning-tree choice dominates greedy-embedding stretch (Blasius
    et al. 2020: random 37.5% -> BFS 18.2% -> BC-tree 14.0% average):
    edges that carry many shortest paths should be tree edges, so greedy
    routes that follow the tree follow shortest paths. Betweenness is
    approximated from ``k_samples`` source pivots (their KADABRA role).
    Returns the tree as an adjacency dict over the same nodes, suitable
    for ``sarkar_nd_coords(..., tree_adj=...)``. Caution (Phase 6b):
    unconstrained BC-trees come out deeper than BFS trees, which shrinks
    the per-edge budget tau - prefer :func:`bc_bfs_tree` at scale.
    """
    graph, bc = _edge_betweenness(adj, k_samples, seed)
    nx.set_edge_attributes(graph, bc, "bc")
    tree = nx.maximum_spanning_tree(graph, weight="bc")
    tree_adj: dict = {v: {} for v in adj}
    for u, v in tree.edges:
        w = adj[u].get(v, adj[v].get(u, 1.0))
        tree_adj[u][v] = w
        tree_adj[v][u] = w
    return tree_adj


def reciprocal_bfs_tree(adj: dict, prefer_reciprocal: bool = True) -> dict:
    """BFS-depth spanning tree of a directed graph, preferring two-way edges.

    On a directed graph a tree edge only restores Kleinberg's fallback
    move (walk the tree toward the target) in the directions it can
    actually be traversed, so a tree built blind to direction wastes its
    delivery guarantee on edges greedy cannot take. Every node keeps its
    exact BFS depth from the double-sweep center of the *undirected
    view* (identical radial budget to the plain BFS tree), but among the
    depth-minimal neighbors each node picks a parent connected by a
    reciprocal edge when one exists - one-way tree edges appear only
    where the reciprocal subgraph offers no alternative.

    ``prefer_reciprocal=False`` gives the direction-blind control with
    the same depths and root, isolating the parent choice for paired
    comparisons. Returns a symmetric adjacency dict for
    ``sarkar_nd_coords(..., tree_adj=...)``.
    """
    from collections import deque

    und: dict = {v: {} for v in adj}
    for u, nbrs in adj.items():
        for v in nbrs:
            und[u][v] = True
            und[v][u] = True

    def bfs(start):
        parent = {start: None}
        queue = deque([start])
        last = start
        while queue:
            u = queue.popleft()
            last = u
            for v in und[u]:
                if v not in parent:
                    parent[v] = u
                    queue.append(v)
        return parent, last

    _, far1 = bfs(next(iter(adj)))
    parent, far2 = bfs(far1)
    path = [far2]
    while parent[path[-1]] is not None:
        path.append(parent[path[-1]])
    root = path[len(path) // 2]

    depth = {root: 0}
    queue = deque([root])
    while queue:
        u = queue.popleft()
        for v in und[u]:
            if v not in depth:
                depth[v] = depth[u] + 1
                queue.append(v)
    if len(depth) < len(adj):
        raise ValueError(f"{len(adj) - len(depth)} nodes unreachable from root {root!r}")

    def reciprocal(u, v) -> bool:
        return v in adj[u] and u in adj[v]

    tree_adj: dict = {v: {} for v in adj}
    for v in adj:
        if v == root:
            continue
        candidates = [u for u in und[v] if depth[u] == depth[v] - 1]
        best = max(candidates, key=lambda u: reciprocal(u, v)) if prefer_reciprocal else (
            candidates[0]
        )
        w = adj[v].get(best, adj[best].get(v, 1.0))
        tree_adj[best][v] = w
        tree_adj[v][best] = w
    return tree_adj


def bc_bfs_tree(adj: dict, k_samples: int = 256, seed: int = 42) -> dict:
    """BFS-depth spanning tree with parents chosen by betweenness.

    The Phase 6b hybrid: every node keeps its exact BFS depth from the
    double-sweep center (so the embedding's radial budget is identical
    to the BFS tree's), but among the depth-minimal neighbors each node
    picks the parent connected by the highest-betweenness edge - the
    stretch lever of :func:`bc_spanning_tree` at zero depth cost.
    """
    from collections import deque

    _graph, bc = _edge_betweenness(adj, k_samples, seed)

    def bfs(start):
        parent = {start: None}
        queue = deque([start])
        last = start
        while queue:
            u = queue.popleft()
            last = u
            for v in adj[u]:
                if v not in parent:
                    parent[v] = u
                    queue.append(v)
        return parent, last

    # double-sweep midpoint, the same root rule the embeddings use
    _, far1 = bfs(next(iter(adj)))
    parent, far2 = bfs(far1)
    path = [far2]
    while parent[path[-1]] is not None:
        path.append(parent[path[-1]])
    root = path[len(path) // 2]

    depth = {root: 0}
    queue = deque([root])
    while queue:
        u = queue.popleft()
        for v in adj[u]:
            if v not in depth:
                depth[v] = depth[u] + 1
                queue.append(v)
    if len(depth) < len(adj):
        raise ValueError(f"{len(adj) - len(depth)} nodes unreachable from root {root!r}")

    def edge_bc(u, v) -> float:
        return bc.get((u, v), bc.get((v, u), 0.0))

    tree_adj: dict = {v: {} for v in adj}
    for v in adj:
        if v == root:
            continue
        best = max(
            (u for u in adj[v] if depth[u] == depth[v] - 1),
            key=lambda u: edge_bc(u, v),
        )
        w = adj[best].get(v, adj[v].get(best, 1.0))
        tree_adj[best][v] = w
        tree_adj[v][best] = w
    return tree_adj
