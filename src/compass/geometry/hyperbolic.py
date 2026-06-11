"""Poincare-disk hyperbolic geometry (NumPy-only, per stack decision).

Points are numpy arrays of shape (2,) strictly inside the unit disk.
Hyperbolic space grows exponentially with radius -- the geometry of
tree-like / scale-free networks the way the flat plane is the geometry
of road grids.

Numerical note: a point at hyperbolic distance r from the origin sits at
Euclidean radius tanh(r/2), so 1 - |p|^2 ~ 4 e^{-r}. Beyond r ~ 35 that
factor underflows double precision and distances degenerate; embeddings
here keep depth * edge-length within that budget.
"""

import math

import numpy as np


def poincare_distance(p: np.ndarray, q: np.ndarray) -> float:
    """Hyperbolic distance between two points of the unit disk."""
    dp = 1.0 - float(p @ p)
    dq = 1.0 - float(q @ q)
    if dp <= 0.0 or dq <= 0.0:
        raise ValueError("points must lie strictly inside the unit disk")
    diff = p - q
    return math.acosh(1.0 + 2.0 * float(diff @ diff) / (dp * dq))
