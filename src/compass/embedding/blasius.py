"""Blasius et al.'s 2D adaptive greedy embedding, at any precision.

Blasius, Friedrich, Katzmann, Krohmer, "Hyperbolic Embeddings for
Near-Optimal Greedy Routing" (ALENEX 2018 / JEA 2020). A BFS spanning
tree is laid out in the hyperbolic plane; every node of tree-degree m sits
at the centre of an ideal m-gon of inradius ell(m), children fan out at
exactly equal angles (the parent takes one slot), and the edge to a node
has length 2 * max(ell(parent), ell(child)).

Two constructions, so precision and representation can be separated:

* :func:`blasius_disk_mp` - Poincare-disk Mobius placement in mpmath at a
  chosen binary precision (their MPFR protocol at high precision; at 53
  bits the disk itself caps the radius at ~37, see below).
* :func:`blasius_polar` - the same placement done natively in polar
  coordinates (r, theta) with cancellation-free formulas, on any backend
  (``FLOAT64`` = plain doubles, or :func:`mp_backend`). Polar is the
  representation Blasius et al. round their coordinates to.

Why representation matters: a float64 Poincare-disk point has
|z| <= 1 - 2^-53, i.e. hyperbolic radius <= 2*atanh(1 - 2^-53) ~ 37.4. The
adaptive embedding of as-caida reaches radius ~54, so a disk double cannot
even *store* it; a polar double stores r = 54 exactly and pays instead in
angular resolution (theta to ~1e-16 absolute).

Polar placement formulas (u at (r_u, theta_u); child at hyperbolic
distance tau, direction psi in u's frame, psi = 0 pointing away from the
origin). All terms are sums of non-negatives except the sinh(r_u - tau)
term, which is exact from its argument:

    cosh r_c   = cosh(r_u - tau) + 2 sinh r_u sinh tau cos^2(psi/2)
    dtheta     = atan2(sinh tau sin psi,
                       sinh(r_u - tau) + 2 sinh tau cosh r_u cos^2(psi/2))
    beta       = atan2(sinh r_u |sin psi|,
                       sinh(tau - r_u) + 2 sinh r_u cosh tau cos^2(psi/2))

beta is the interior angle at the child between child->u and
child->origin; the parent's direction in the child's frame is then
-(pi - beta) * sign(psi).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import SimpleNamespace

import mpmath as mp

from compass.embedding.sarkar import _approx_center, _bfs_tree


def ideal_polygon_radius(m, M=math):
    """Inradius of an ideal m-gon, cancellation-free: -ln tan(pi / 2m).

    Equal to 2*atanh(1/cos(pi/m) - tan(pi/m)) (Blasius Lemma 3.2; the form
    in compass.embedding.sarkar), since 1/cos x - tan x = tan(pi/4 - x/2)
    and (1 + tan(pi/4 - a)) / (1 - tan(pi/4 - a)) = cot a. The library form
    feeds atanh an argument near 1 for large m; this one never cancels.
    """
    m = max(m, 3)
    return -M.log(M.tan(M.pi / (2 * m)))


@dataclass
class Tree:
    root: int
    children: dict
    parent: dict
    order: list
    tdeg: dict
    depth: int
    max_fanout: int


def spanning_tree(adj: dict, root=None) -> Tree:
    """BFS tree from the double-sweep centre (same root as every Sarkar run)."""
    root = _approx_center(adj) if root is None else root
    children, parent, order = _bfs_tree(adj, root)
    tdeg = {v: len(children[v]) + (0 if parent[v] is None else 1) for v in order}
    depth = {root: 0}
    for v in order[1:]:
        depth[v] = depth[parent[v]] + 1
    return Tree(root, children, parent, order, tdeg, max(depth.values()), max(tdeg.values()))


def _edge_lengths(tree: Tree, M) -> dict:
    """tau(c) = 2 * max(ell(parent), ell(c)); leaves (tdeg < 2) get ell = 0."""
    cache: dict = {}

    def ell(v):
        k = tree.tdeg[v]
        if k < 2:
            return M.mpf(0) if M is not math else 0.0
        if k not in cache:
            cache[k] = ideal_polygon_radius(k, M)
        return cache[k]

    return {c: 2 * max(ell(tree.parent[c]), ell(c)) for c in tree.order[1:]}


# ---------------------------------------------------------------- backends

FLOAT64 = SimpleNamespace(
    name="float64",
    pi=math.pi,
    sin=math.sin,
    cos=math.cos,
    tan=math.tan,
    sinh=math.sinh,
    cosh=math.cosh,
    acosh=math.acosh,
    atan2=math.atan2,
    log=math.log,
    zero=0.0,
    wrap=lambda x: math.remainder(x, 2.0 * math.pi),
)


def mp_backend(prec: int) -> SimpleNamespace:
    """mpmath functions; callers must run under ``mp.workprec(prec)``."""
    return SimpleNamespace(
        name=f"mp{prec}",
        prec=prec,
        pi=None,  # read mp.pi lazily, under the active precision
        sin=mp.sin,
        cos=mp.cos,
        tan=mp.tan,
        sinh=mp.sinh,
        cosh=mp.cosh,
        acosh=mp.acosh,
        atan2=mp.atan2,
        log=mp.log,
        mpf=mp.mpf,
        zero=None,
        wrap=lambda x: x - 2 * mp.pi * mp.nint(x / (2 * mp.pi)),
    )


class _MpProxy:
    """Backend view with pi/zero bound at the current mpmath precision."""

    def __init__(self, b):
        self.__dict__.update(vars(b))
        self.pi = +mp.pi
        self.zero = mp.mpf(0)


# ----------------------------------------------------------- constructions


def blasius_polar(adj: dict, backend=FLOAT64, tree: Tree | None = None) -> dict:
    """Adaptive embedding built natively in polar coordinates.

    Returns ``{node: (r, theta)}`` in the backend's number type. With
    ``FLOAT64`` this is Blasius's construction with no extended precision
    anywhere - the fair float64 version of their experiment.
    """
    tree = spanning_tree(adj) if tree is None else tree
    if backend is FLOAT64:
        return _polar(tree, FLOAT64, math)
    with mp.workprec(backend.prec):
        return _polar(tree, _MpProxy(backend), mp)


def _polar(tree: Tree, B, M) -> dict:
    tau = _edge_lengths(tree, M if M is mp else math)
    pi = B.pi
    pos = {tree.root: (B.zero, B.zero)}
    psi_par: dict = {}
    for u in tree.order:
        kids = tree.children[u]
        if not kids:
            continue
        if u == tree.root:
            slots = len(kids)
            for k, c in enumerate(kids):
                pos[c] = (tau[c], B.wrap(2 * pi * k / slots))
                psi_par[c] = pi  # the root is straight back toward the origin
            continue
        ru, thu = pos[u]
        sh_ru, ch_ru = B.sinh(ru), B.cosh(ru)
        slots = len(kids) + 1
        for k, c in enumerate(kids):
            t = tau[c]
            psi = B.wrap(psi_par[u] + 2 * pi * (k + 1) / slots)
            sh_t, ch_t = B.sinh(t), B.cosh(t)
            c2 = B.cos(psi / 2) ** 2
            s_psi = B.sin(psi)
            rc = B.acosh(B.cosh(ru - t) + 2 * sh_ru * sh_t * c2)
            dth = B.atan2(sh_t * s_psi, B.sinh(ru - t) + 2 * sh_t * ch_ru * c2)
            beta = B.atan2(sh_ru * abs(s_psi), B.sinh(t - ru) + 2 * sh_ru * ch_t * c2)
            psi_par[c] = (beta - pi) if psi > 0 else (pi - beta)
            pos[c] = (rc, B.wrap(thu + dth))
    return pos


def blasius_disk_mp(adj: dict, prec: int, tree: Tree | None = None) -> tuple[dict, int]:
    """Poincare-disk Mobius construction at ``prec`` bits -> polar coords.

    Their MPFR protocol at high ``prec``. A point that rounds onto or past
    the unit circle is clamped to |z| = 1 - 2^-(prec-2) (the largest safely
    representable radius); returns ``({node: (r, theta)}, n_clamped)`` with
    r, theta as mpf at ``prec`` bits.
    """
    tree = spanning_tree(adj) if tree is None else tree
    with mp.workprec(prec):
        tau = _edge_lengths(tree, mp)
        rim = 1 - mp.mpf(2) ** (-(prec - 2))
        pos = {tree.root: mp.mpc(0)}
        clamped = 0
        for u in tree.order:
            kids = tree.children[u]
            if not kids:
                continue
            z = pos[u]
            if u == tree.root:
                slots, phi, off = len(kids), mp.mpf(0), 0
            else:
                zp = pos[tree.parent[u]]
                phi = mp.arg((zp - z) / (1 - mp.conj(z) * zp))
                slots, off = len(kids) + 1, 1
            for k, c in enumerate(kids):
                w = mp.tanh(tau[c] / 2) * mp.expj(phi + 2 * mp.pi * (k + off) / slots)
                den = 1 + mp.conj(z) * w
                p = (w + z) / den if den != 0 else w
                if abs(p) >= rim:
                    p = p * (rim / abs(p))
                    clamped += 1
                pos[c] = p
        polar = {v: (2 * mp.atanh(abs(p)), mp.arg(p)) for v, p in pos.items()}
    return polar, clamped


def to_float64(polar: dict) -> dict:
    """Round polar coordinates to doubles (their 'double-rounded' protocol)."""
    return {v: (float(r), float(t)) for v, (r, t) in polar.items()}


# ------------------------------------------------------------- navigation


def polar_cosh_distance(a, b) -> float:
    """cosh of the hyperbolic distance between polar points, in float64.

    cosh d = cosh(r1 - r2) + 2 sinh r1 sinh r2 sin^2(dtheta / 2): a sum of
    non-negatives, so no cancellation; cosh is monotone in d, so greedy can
    compare it directly (skipping acosh, which is ill-conditioned near 1).
    """
    (r1, t1), (r2, t2) = a, b
    s = math.sin(math.remainder(t1 - t2, 2.0 * math.pi) / 2.0)
    return math.cosh(r1 - r2) + 2.0 * math.sinh(r1) * math.sinh(r2) * s * s


def polar_cosh_distance_mp(a, b):
    """Same as :func:`polar_cosh_distance` in mpmath (current precision)."""
    (r1, t1), (r2, t2) = a, b
    s = mp.sin((t1 - t2) / 2)
    return mp.cosh(r1 - r2) + 2 * mp.sinh(r1) * mp.sinh(r2) * s * s


def polar_score(current, neighbor, target) -> float:
    """Greedy score for float64 polar coordinates (remaining cosh-distance)."""
    return polar_cosh_distance(neighbor, target)


def polar_score_mp(current, neighbor, target):
    return polar_cosh_distance_mp(neighbor, target)
