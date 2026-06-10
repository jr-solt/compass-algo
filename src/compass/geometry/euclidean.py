"""Planar distance and bearing for (x, z) coordinates.

Coordinates are numpy arrays of shape (2,). Bearings are radians in
(-pi, pi] as returned by atan2; angular differences are wrapped so that
opposite directions differ by pi, never more.
"""

import math

import numpy as np


def distance(p: np.ndarray, q: np.ndarray) -> float:
    """Euclidean distance between two points."""
    return float(np.linalg.norm(q - p))


def bearing(p: np.ndarray, q: np.ndarray) -> float:
    """Direction of travel from p to q, in radians."""
    d = q - p
    return math.atan2(d[1], d[0])


def angle_diff(a: float, b: float) -> float:
    """Absolute difference between two bearings, wrapped into [0, pi]."""
    return abs(math.remainder(a - b, math.tau))
