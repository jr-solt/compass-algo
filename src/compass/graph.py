"""Shared graph substrate.

Every routing algorithm in :mod:`compass.routing` consumes this one
representation, so explored-node counts are implementation-independent:

- ``adj``: dict mapping node id -> dict of neighbor id -> edge weight (float)
- ``coords``: dict mapping node id -> numpy array of coordinates
  (Euclidean ``(x, z)`` or Poincare-disk, depending on the embedding)

Builders here convert from networkx graphs and from frozen GraphML files
in ``data/`` (produced by ``experiments/fetch_data.py``).
"""
