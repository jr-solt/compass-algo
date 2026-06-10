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
