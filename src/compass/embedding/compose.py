"""Stack coordinate systems into one higher-dimensional embedding.

Each input block is centered and divided by its RMS spread (root mean
square distance from its centroid), so blocks built in incompatible units
-- meters of geography, unit steps of dial space -- end up the same size
before concatenation. With equal weights every block then contributes
equally to distances and angles in the stacked space: geography 50 /
dial 50 for two blocks.

Consumers need no changes: ``distance_score`` already works in any
dimension and ``angle_score`` compares difference vectors, which is
dimension-agnostic.
"""

import numpy as np


def stack_coords(
    blocks: list[dict],
    weights: list[float] | None = None,
) -> dict[int, np.ndarray]:
    """Concatenate coordinate dicts (same keys) into one embedding.

    Each block is normalized to unit RMS spread, then scaled by its
    weight. Default weights are equal: every block counts the same.
    """
    if not blocks:
        raise ValueError("need at least one coordinate block")
    nodes = list(blocks[0])
    if any(set(b) != set(nodes) for b in blocks[1:]):
        raise ValueError("all blocks must cover the same nodes")
    if weights is None:
        weights = [1.0] * len(blocks)

    parts = []
    for coords, w in zip(blocks, weights, strict=True):
        pts = np.stack([np.asarray(coords[n], dtype=float) for n in nodes])
        centered = pts - pts.mean(axis=0)
        rms = float(np.sqrt((centered**2).sum(axis=1).mean()))
        if rms == 0.0:
            raise ValueError("a coordinate block has zero spread")
        parts.append(w * centered / rms)

    stacked = np.hstack(parts)
    return {n: stacked[i] for i, n in enumerate(nodes)}
