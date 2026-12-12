"""Phase 7b: is the s3d-ada embedding Delaunay (Voronoi dual = spanning tree)?

Prior art (see notes, Phase 7a addendum): Sarkar (GD 2011) proves his 2D tree
construction is a Delaunay embedding - Voronoi cells of u, v touch iff uv is a tree
edge - and De Sa et al. (ICML 2018) extend it to H^n. Our s3d-ada swaps Sarkar's fixed
edge length for Blasius-style adaptive lengths 2*max(ell(parent), ell(child)) with a
measured sphere-code angle. This phase checks the property survives.

Test. Delaunay(tree) <=> for every node v, the *tree-local cell*
    L(v) = {y : d(y, v) <= d(y, u) for every tree neighbour u}
equals the Voronoi cell (v is globally nearest to every y in L(v)). L(v) contains
Vor(v) always, so a violation is a point y in L(v) with some other node closer -
exactly a point where tree-only greedy would stop at the wrong node.

Two samplers per node v:
  * radial: y = v (+) tanh(s/2) u, u uniform direction, s log-uniform in
    [0.01, 30] - covers near-field and the unbounded far parts of the cell;
  * bisector: y on the perpendicular bisector of a tree edge (v, u), pushed sideways
    along it - the boundary, where a non-tree cell would have to touch.
Points are clamped to the embedding's own representable radius (|x| <= 1 - 1e-12).
Plus an end-to-end check: tree-edges-only strict greedy from random sources to
random points must land on the globally nearest node.

Controls: s3d-fix (Sarkar-style fixed tau - also Delaunay by Sarkar's theorem *when
tau is large enough for every fan-out*, so expect violations where hubs starve) and
a jittered copy of s3d-ada (each node moved 0.3 in a random direction - must
produce violations, or the test is vacuous).

Run: uv run python experiments/phase7b_delaunay_check.py
Results: results/phase7b_delaunay_check.csv
"""

from __future__ import annotations

import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from phase7a_neural_overlay import hk_graph, mesh_graph  # sibling experiment module

from compass.embedding import sarkar_nd_coords
from compass.embedding.sarkar import _approx_center, _bfs_tree
from compass.graph import from_networkx

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
SEED = 42
MAX_NORM = 1.0 - 1e-12
CHUNK = 2_000


def mobius_add(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Row-wise x (+) y in the Poincare ball (x, y: (k, d) or broadcastable)."""
    xy = (x * y).sum(-1, keepdims=True)
    xx = (x * x).sum(-1, keepdims=True)
    yy = (y * y).sum(-1, keepdims=True)
    return ((1 + 2 * xy + yy) * x + (1 - xx) * y) / (1 + 2 * xy + xx * yy)


def clamp(y: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(y, axis=-1, keepdims=True)
    return np.where(n > MAX_NORM, y * (MAX_NORM / n), y)


def unit(rng, k, d):
    v = rng.normal(size=(k, d))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


class Emb:
    def __init__(self, coords: dict, tree_nbrs: list[np.ndarray]):
        n = len(coords)
        self.X = np.stack([coords[i] for i in range(n)])
        self.den = 1.0 - (self.X**2).sum(1)
        self.nbrs = tree_nbrs
        self.n = n

    def keys(self, Y: np.ndarray) -> np.ndarray:
        """(k, n) matrix monotone in d(y_i, x_j) for each fixed row y_i."""
        # direct differences: the expanded |y|^2 - 2 y.x + |x|^2 form cancels
        # catastrophically near the rim, where d2 ~ den ~ 1e-12
        out = np.empty((len(Y), self.n))
        step = max(1, 4_000_000 // (self.n * self.X.shape[1]))
        for i in range(0, len(Y), step):
            diff = Y[i : i + step, None, :] - self.X[None, :, :]
            out[i : i + step] = (diff * diff).sum(-1) / self.den[None, :]
        return out


def violations(emb: Emb, v: int, Y: np.ndarray, log: list | None = None):
    """Points of Y inside L(v) (ties count as inside) and those with another node
    strictly closer than v. Returns (n_in_cell, n_violations, worst relative gap);
    appends (v, intruder, r_y, rel_gap) per violation to ``log``."""
    K = emb.keys(Y)
    own = K[:, v]
    nb = emb.nbrs[v]
    in_cell = (own[:, None] <= K[:, nb]).all(1) if nb.size else np.ones(len(Y), bool)
    if not in_cell.any():
        return 0, 0, 0.0
    Kc = K[in_cell]
    Kc_own = own[in_cell]
    Kc[:, v] = np.inf
    best = Kc.min(1)
    rel = (Kc_own - best) / np.maximum(Kc_own, 1e-300)  # >0: someone beats v
    bad = rel > 1e-9
    if log is not None and bad.any():
        intr = Kc.argmin(1)[bad]
        ry = 2 * np.arctanh(np.minimum(np.linalg.norm(Y[in_cell][bad], axis=1), MAX_NORM))
        log += [(v, int(a), float(b), float(c)) for a, b, c in zip(intr, ry, rel[bad], strict=True)]
    return int(in_cell.sum()), int(bad.sum()), float(rel.max()) if bad.any() else 0.0


def sample_radial(emb: Emb, v: int, rng, k: int) -> np.ndarray:
    s = np.exp(rng.uniform(np.log(0.01), np.log(30.0), size=(k, 1)))
    u = unit(rng, k, emb.X.shape[1]) * np.tanh(s / 2)
    return clamp(mobius_add(np.broadcast_to(emb.X[v], u.shape), u))


def sample_bisector(emb: Emb, v: int, rng, k: int) -> np.ndarray:
    """Points on bisectors of v's tree edges, slid sideways by log-uniform amounts."""
    nb = emb.nbrs[v]
    if nb.size == 0:
        return np.empty((0, emb.X.shape[1]))
    x = emb.X[v]
    out = []
    per = max(1, k // nb.size)
    for u in nb:
        w = mobius_add(-x[None], emb.X[u][None])[0]  # u seen from v at the origin
        r_w = 2 * np.arctanh(min(np.linalg.norm(w), MAX_NORM))
        e = w / np.linalg.norm(w)
        m = e * np.tanh(r_w / 4)  # midpoint of the edge (distance r_w/2 from origin)
        side = unit(rng, per, len(e))
        side -= (side @ e)[:, None] * e[None]  # tangent directions orthogonal to edge
        side /= np.linalg.norm(side, axis=1, keepdims=True)
        t = np.exp(rng.uniform(np.log(0.01), np.log(30.0), size=(per, 1)))
        # move along the bisector: from the midpoint, geodesic orthogonal to the edge
        to_m = mobius_add(np.broadcast_to(m, side.shape), side * np.tanh(t / 2))
        out.append(mobius_add(np.broadcast_to(x, to_m.shape), to_m))
    return clamp(np.concatenate(out))


def tree_of(adj: dict, root=None):
    if root is None:
        root = _approx_center(adj)
    children, parent, order = _bfs_tree(adj, root)
    depth = {root: 0}
    for v in order[1:]:
        depth[v] = depth[parent[v]] + 1
    nbrs = []
    for v in range(len(adj)):
        ns = list(children[v]) + ([] if parent[v] is None else [parent[v]])
        nbrs.append(np.array(ns, dtype=np.int64))
    return nbrs, depth


def tree_greedy_points(emb: Emb, rng, trials: int):
    """Tree-edges-only strict greedy to random points; landed on nearest?"""
    d = emb.X.shape[1]
    hits = 0
    for _ in range(trials):
        r = rng.uniform(0, 30.0)
        y = clamp(unit(rng, 1, d) * np.tanh(r / 2))[0]
        k = emb.keys(y[None])[0]
        cur = int(rng.integers(emb.n))
        while True:
            nb = emb.nbrs[cur]
            j = nb[np.argmin(k[nb])] if nb.size else cur
            if k[j] < k[cur]:
                cur = int(j)
            else:
                break
        hits += k[cur] <= k.min() * (1 + 1e-9)
    return hits


def radius(emb: Emb, i: int) -> float:
    return float(2 * np.arctanh(min(np.linalg.norm(emb.X[i]), MAX_NORM)))


def run(gname, emb_name, emb, per_node, rng, rows, tree_depth):
    t0 = time.perf_counter()
    nodes = np.arange(emb.n)
    if emb.n > 5_000:
        nodes = rng.choice(emb.n, 2_000, replace=False)
    log: list = []
    tot = {"radial": [0, 0, 0.0], "bisector": [0, 0, 0.0]}
    bad_nodes = set()
    for v in nodes:
        for kind, fn in (("radial", sample_radial), ("bisector", sample_bisector)):
            Y = fn(emb, int(v), rng, per_node)
            if len(Y) == 0:
                continue
            n_in, n_bad, worst = violations(emb, int(v), Y, log)
            tot[kind][0] += n_in
            tot[kind][1] += n_bad
            tot[kind][2] = max(tot[kind][2], worst)
            if n_bad:
                bad_nodes.add(int(v))
    hits = tree_greedy_points(emb, rng, 2_000)
    # where do violations live? coincident stored coordinates = precision collapse
    _, inv, cnt = np.unique(emb.X, axis=0, return_inverse=True, return_counts=True)
    dup_nodes = int((cnt[inv.ravel()] > 1).sum())
    if log:
        lv = np.array([radius(emb, a) for a, _, _, _ in log])
        li = np.array([radius(emb, b) for _, b, _, _ in log])
        hop = np.array([tree_depth[a] - tree_depth[b] for a, b, _, _ in log])
        coinc = np.array([np.array_equal(emb.X[a], emb.X[b]) for a, b, _, _ in log])
        gap = np.array([g for *_, g in log])
        viol_desc = (
            f"r_v min/med {lv.min():.1f}/{np.median(lv):.1f}, r_intruder min "
            f"{li.min():.1f}, coincident {coinc.mean():.0%}, gap<1e-3 "
            f"{(gap < 1e-3).mean():.0%}, depth diff med {np.median(np.abs(hop)):.0f}"
        )
        min_r_viol = float(min(lv.min(), li.min()))
    else:
        viol_desc, min_r_viol = "-", float("nan")
    r_max = float(2 * np.arctanh(np.sqrt(1 - emb.den.min())))
    row = {
        "graph": gname,
        "embedding": emb_name,
        "nodes": emb.n,
        "nodes_tested": len(nodes),
        "max_radius": r_max,
        "radial_in_cell": tot["radial"][0],
        "radial_violations": tot["radial"][1],
        "bisector_in_cell": tot["bisector"][0],
        "bisector_violations": tot["bisector"][1],
        "worst_rel_gap": max(tot["radial"][2], tot["bisector"][2]),
        "nodes_with_violation": len(bad_nodes),
        "tree_greedy_points_hit": hits,
        "tree_greedy_points_trials": 2_000,
        "duplicate_coord_nodes": dup_nodes,
        "min_radius_in_violation": min_r_viol,
    }
    rows.append(row)
    print(
        f"{gname:7s} {emb_name:13s} r_max {r_max:5.1f} | radial {row['radial_violations']}"
        f"/{row['radial_in_cell']} | bisector {row['bisector_violations']}"
        f"/{row['bisector_in_cell']} | bad nodes {len(bad_nodes)} | tree-greedy "
        f"{hits}/2000 | dup coords {dup_nodes} | {time.perf_counter() - t0:.0f}s"
        f"\n        violations: {viol_desc}"
    )


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    graphs = {
        "mesh1k": mesh_graph(1_000, SEED),
        "hk1k": hk_graph(1_000, SEED),
        "hk32k": nx.powerlaw_cluster_graph(32_000, 2, 0.3, seed=SEED),
        "tree4k": nx.random_labeled_tree(4_000, seed=SEED),
    }
    rows = []
    for gname, g in graphs.items():
        adj = from_networkx(g).adj
        nbrs, depth = tree_of(adj)
        ada = sarkar_nd_coords(adj, dim=3, seed=SEED, adaptive=True)
        fix = sarkar_nd_coords(adj, dim=3, seed=SEED)
        e_ada = Emb(ada, nbrs)
        per_node = 300 if len(adj) <= 5_000 else 60
        run(gname, "s3d-ada", e_ada, per_node, rng, rows, depth)
        run(gname, "s3d-fix", Emb(fix, nbrs), per_node, rng, rows, depth)
        if gname in ("mesh1k", "hk1k"):
            jit = {}
            for v, x in ada.items():
                u = unit(rng, 1, 3)[0] * np.tanh(0.3 / 2)
                jit[v] = clamp(mobius_add(x[None], u[None]))[0]
            run(gname, "jitter0.3", Emb(jit, nbrs), per_node, rng, rows, depth)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "phase7b_delaunay_check.csv", index=False)


if __name__ == "__main__":
    main()
