"""Landmark MDS: KK-quality coordinates at linear-ish cost.

Kamada-Kawai needs all-pairs shortest paths (impossible at city scale).
Landmark MDS (de Silva & Tenenbaum) approximates it with k single-source
Dijkstras:

1. Pick k landmarks by farthest-point (maxmin) sampling on graph distance.
2. Classical MDS on the k x k landmark-landmark distance matrix.
3. Triangulate every node from its k landmark distances.

The embedding's distances approximate *graph* distances, which is the
property Phase 2 showed makes coordinates route well. Preprocessing cost:
k Dijkstras + one k x k eigendecomposition.
"""

import random

import numpy as np

from compass.routing.dijkstra import single_source_distances


def select_landmarks(adj: dict, k: int, seed: int = 42) -> tuple[list, dict]:
    """Farthest-point sampling; returns landmarks and their distance maps."""
    rng = random.Random(seed)
    nodes = list(adj)
    landmarks = [rng.choice(nodes)]
    dist_maps = {landmarks[0]: single_source_distances(adj, landmarks[0])}
    # distance from each node to its nearest chosen landmark
    nearest = dict(dist_maps[landmarks[0]])
    while len(landmarks) < k:
        farthest = max(nearest, key=nearest.get)
        landmarks.append(farthest)
        dist_maps[farthest] = single_source_distances(adj, farthest)
        for node, d in dist_maps[farthest].items():
            if d < nearest.get(node, np.inf):
                nearest[node] = d
    return landmarks, dist_maps


def landmark_mds_coords(adj: dict, k: int = 16, seed: int = 42) -> dict[int, np.ndarray]:
    """Embed every node in 2D from its graph distances to k landmarks."""
    if k < 3:
        raise ValueError("need at least 3 landmarks for a 2D embedding")
    landmarks, dist_maps = select_landmarks(adj, k, seed=seed)
    nodes = list(adj)

    # squared landmark-landmark distances, double-centered
    delta = np.array([[dist_maps[a][b] ** 2 for b in landmarks] for a in landmarks])
    mu = delta.mean(axis=0)
    b_mat = -0.5 * (delta - mu[None, :] - mu[:, None] + delta.mean())
    eigvals, eigvecs = np.linalg.eigh(b_mat)
    order = np.argsort(eigvals)[::-1][:2]
    lam = eigvals[order]
    if np.any(lam <= 0):
        raise ValueError("landmark distances do not support a 2D embedding")
    vecs = eigvecs[:, order]  # (k, 2)

    # triangulation operator: x = -0.5 * (v_i / sqrt(lam_i)) . (delta_node - mu)
    sharp = vecs / np.sqrt(lam)[None, :]  # (k, 2)
    delta_nodes = np.array(
        [[dist_maps[a][node] ** 2 for a in landmarks] for node in nodes]
    )  # (n, k)
    xy = -0.5 * (delta_nodes - mu[None, :]) @ sharp  # (n, 2)
    return {node: xy[i] for i, node in enumerate(nodes)}
