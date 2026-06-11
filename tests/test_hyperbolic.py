"""Poincare-disk distance: known values, metric axioms, domain checks."""

import math
import random

import numpy as np
import pytest

from compass.geometry.hyperbolic import poincare_distance


def random_disk_point(rng: random.Random, max_radius: float = 0.95) -> np.ndarray:
    radius = max_radius * math.sqrt(rng.random())
    angle = rng.uniform(0.0, 2.0 * math.pi)
    return np.array([radius * math.cos(angle), radius * math.sin(angle)])


def test_distance_from_origin_is_2_artanh_r() -> None:
    for r in (0.1, 0.5, 0.9, 0.999):
        p = np.array([r, 0.0])
        assert math.isclose(poincare_distance(np.zeros(2), p), 2.0 * math.atanh(r), rel_tol=1e-12)


def test_metric_axioms() -> None:
    rng = random.Random(42)
    for _ in range(200):
        p, q, s = (random_disk_point(rng) for _ in range(3))
        assert poincare_distance(p, p) == 0.0
        d_pq = poincare_distance(p, q)
        assert d_pq > 0
        assert math.isclose(d_pq, poincare_distance(q, p), rel_tol=1e-12)
        assert d_pq <= poincare_distance(p, s) + poincare_distance(s, q) + 1e-9


def test_exponential_growth() -> None:
    # equal Euclidean spacing near the rim costs vastly more than near the center
    near = poincare_distance(np.array([0.0, 0.0]), np.array([0.05, 0.0]))
    far = poincare_distance(np.array([0.9, 0.0]), np.array([0.95, 0.0]))
    assert far > 5 * near


def test_rejects_points_outside_disk() -> None:
    with pytest.raises(ValueError):
        poincare_distance(np.array([1.0, 0.0]), np.zeros(2))
    with pytest.raises(ValueError):
        poincare_distance(np.zeros(2), np.array([0.8, 0.7]))
