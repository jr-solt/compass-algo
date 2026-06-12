"""Hyperbolic compass score: origin reduction, isometry invariance, degeneracy."""

import math
import random

import numpy as np
import pytest

from compass.routing import angle_score, hyperbolic_compass_score


def mobius(a: complex, z: complex) -> complex:
    """Mobius translation of the disk moving the origin to a."""
    return (z + a) / (1 + a.conjugate() * z)


def test_at_origin_equals_euclidean_angle_score():
    # geodesics through the origin are straight lines, so the hyperbolic
    # angle must equal the plain Euclidean angle there
    rng = random.Random(0)
    origin = np.zeros(2)
    for _ in range(50):
        n = np.array([rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6)])
        t = np.array([rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6)])
        assert hyperbolic_compass_score(origin, n, t) == pytest.approx(
            angle_score(origin, n, t), abs=1e-12
        )


def test_invariant_under_mobius_translation():
    # angles are preserved by hyperbolic isometries: translating all three
    # points must not change the score
    rng = random.Random(1)
    for _ in range(50):
        pts = [complex(rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5)) for _ in range(3)]
        a = complex(rng.uniform(-0.4, 0.4), rng.uniform(-0.4, 0.4))
        before = hyperbolic_compass_score(*(np.array([p.real, p.imag]) for p in pts))
        moved = [mobius(a, p) for p in pts]
        after = hyperbolic_compass_score(*(np.array([p.real, p.imag]) for p in moved))
        assert after == pytest.approx(before, abs=1e-9)


def test_collinear_extremes_on_a_diameter():
    p = np.array([0.2, 0.0])
    ahead = np.array([0.6, 0.0])
    behind = np.array([-0.5, 0.0])
    assert hyperbolic_compass_score(p, ahead, ahead) == pytest.approx(0.0, abs=1e-12)
    assert hyperbolic_compass_score(p, ahead, behind) == pytest.approx(math.pi, abs=1e-9)


def test_degenerate_directions_score_zero():
    p = np.array([0.3, -0.1])
    t = np.array([0.5, 0.2])
    assert hyperbolic_compass_score(p, p, t) == 0.0
    assert hyperbolic_compass_score(p, t, p) == 0.0
