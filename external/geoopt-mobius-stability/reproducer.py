"""Catastrophic cancellation in geoopt's _mobius_add denominator (k=-1).

Mirrors geoopt/manifolds/stereographic/math.py in float64 numpy:
    num   = (1 - 2*k*xy - k*y2) * x + (1 + k*x2) * y
    denom = 1 - 2*k*xy + k**2 * x2*y2   -> clamp_min(1e-15)
Reference computed with mpmath at 60 digits.

Run: uv run --with mpmath python reproducer.py
"""

import mpmath as mp
import numpy as np

mp.mp.dps = 60


def mobius_add_textbook(x, y):
    x2, y2, xy = x @ x, y @ y, x @ y
    num = (1 + 2 * xy + y2) * x + (1 - x2) * y
    denom = 1 + 2 * xy + x2 * y2
    return num / max(denom, 1e-15)  # geoopt's clamp


def mobius_add_factored(x, y):
    # identity: 1 + 2<x,y> + |x|^2|y|^2 = |x+y|^2 + (1-|x|^2)(1-|y|^2)
    #           1 + 2<x,y> + |y|^2     = |x+y|^2 + (1-|x|^2)
    s, dx, dy = (x + y) @ (x + y), 1 - x @ x, 1 - y @ y
    return ((s + dx) * x + dx * y) / (s + dx * dy)


def mobius_add_ref(x, y):
    xm, ym = [mp.mpf(float(v)) for v in x], [mp.mpf(float(v)) for v in y]
    x2 = sum(v * v for v in xm)
    y2 = sum(v * v for v in ym)
    xy = sum(a * b for a, b in zip(xm, ym))
    denom = 1 + 2 * xy + x2 * y2
    return [((1 + 2 * xy + y2) * a + (1 - x2) * b) / denom for a, b in zip(xm, ym)]


def rel_err(approx, ref):
    e = [abs(mp.mpf(float(a)) - r) for a, r in zip(approx, ref)]
    n = mp.sqrt(sum(v * v for v in e))
    return float(n / mp.sqrt(sum(r * r for r in ref)))


print(f"{'1-|x|':>8} {'textbook rel err':>18} {'factored rel err':>18}")
for delta in (1e-2, 1e-4, 1e-6, 1e-8):
    # near-antipodal pair near the rim: the regime of logmaps between
    # far-apart embedded points (deep trees, HNN attention)
    x = np.array([1 - delta, 0.0])
    y = np.array([-(1 - delta), delta])
    ref = mobius_add_ref(x, y)
    print(
        f"{delta:>8.0e} {rel_err(mobius_add_textbook(x, y), ref):>18.1e} "
        f"{rel_err(mobius_add_factored(x, y), ref):>18.1e}"
    )
