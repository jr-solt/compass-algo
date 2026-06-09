"""Distance and bearing functions for routing decisions.

Planned modules:

- ``euclidean``  -- planar distance and bearing for (x, z) coordinates
- ``hyperbolic`` -- Poincare-disk distance, bearing, and angular error
  (hand-rolled NumPy; no PyTorch/geoopt dependency by design)

Routers are geometry-agnostic: they receive a distance function and a
bearing function, so Euclidean and hyperbolic variants share router code.
"""
