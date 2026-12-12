"""Phase 7f: several embeddings rooted at different devices - hotspot and path length.

7a/7e: one s3d-ada embedding funnels traffic through its spanning-tree root (hottest
device ~20x mean on mesh1k, 3.5x worse than shortest-path routing), and path length
caps what 7e's latency-limited learning can pick up. Here each device keeps k
coordinate sets, one per embedding of a BFS tree rooted at a different device; a
packet carries its embedding id and is forwarded by memoryless strict greedy in that
embedding only (still no routing tables: state = k * 3 * degree floats).

Roots: the usual double-sweep centre first, then farthest-point picks (max min-hop
distance to chosen roots) among central devices (eccentricity <= min + SLACK),
skipping any whose embedding exceeds R_BUDGET (7b: Delaunay breaks at the ~28.3
clamp), so the trees differ but every embedding keeps its point-addressing
guarantee. Each embedding is re-checked for the Delaunay property with the 7b
cell-boundary sampler.

Per-synapse embedding choice: `best` (fewest hops; ties random) or `random` (uniform,
pure load spreading). Traffic: all ordered device pairs (uniform) and the 7a local
wiring weights (p ~ exp(-hops/1.5)). Plus multicast cost of K = 20 random synapses
per neuron when a spike's targets are split across embeddings.

Run: uv run python experiments/phase7f_multi_embedding.py
Results: results/phase7f_multi_embedding.csv
"""

from __future__ import annotations

import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import phase7b_delaunay_check as p7b  # sibling experiment modules
from phase7a_neural_overlay import Net, hk_graph, mesh_graph

from compass.embedding import sarkar_nd_coords
from compass.embedding.sarkar import _approx_center
from compass.graph import from_networkx

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
SEED = 42
KMAX = 4
SLACK = 3
R_BUDGET = 27.5
K_SYN = 20
PER_DEV = 10
LAMBDA = 1.5
LMAX = 96
HASH_MUL = np.int64(1_000_003)


class Emb:
    """One embedding of the device graph: coordinates + strict-greedy next hops."""

    def __init__(self, net: Net, coords: dict):
        self.n = net.n
        self.coords = coords
        self.X = np.stack([coords[i] for i in range(self.n)])
        self.den = 1.0 - (self.X**2).sum(1)
        self.max_radius = float(2 * np.arctanh(np.sqrt((self.X**2).sum(1).max())))
        nb = net.nb
        NH = np.empty((self.n, self.n), dtype=np.int64)
        for t in range(self.n):
            k = ((self.X - self.X[t]) ** 2).sum(1) / self.den
            nk = k[nb]
            j = nk.argmin(1)
            best = nb[np.arange(self.n), j]
            stop = ~(nk[np.arange(self.n), j] < k)
            best[stop] = np.arange(self.n)[stop]
            NH[:, t] = best
        self.NH = NH
        H = np.zeros((self.n, self.n), dtype=np.int32)
        ok = np.zeros((self.n, self.n), dtype=bool)
        for t in range(self.n):
            cur = np.arange(self.n)
            for _ in range(LMAX):
                nxt = NH[cur, t]
                m = nxt != cur
                if not m.any():
                    break
                H[m, t] += 1
                cur = nxt
            ok[:, t] = cur == t
        self.H, self.ok = H, ok


def pick_roots(net: Net, adj: dict, k: int) -> tuple[list[int], list[dict]]:
    """Centre first, then farthest-point among central devices; reject a candidate
    whose embedding exceeds the radius budget (7b: Delaunay breaks at the clamp)."""
    ecc = net.hops.max(1)
    pool = list(np.flatnonzero(ecc <= ecc.min() + SLACK))
    roots, coords = [], []
    first = _approx_center(adj)
    while len(roots) < k and (first is not None or pool):
        if first is not None:
            r, first = first, None
        else:
            d = net.hops[np.ix_(pool, roots)].min(1)
            r = int(pool.pop(int(np.argmax(d))))
        c = sarkar_nd_coords(adj, root=r, dim=3, seed=SEED, adaptive=True)
        rad = 2 * np.arctanh(np.sqrt(max((v**2).sum() for v in c.values())))
        if rad > R_BUDGET:
            continue
        roots.append(r)
        coords.append(c)
        if r in pool:
            pool.remove(r)
    return roots, coords


def unicast_load(embs: list[Emb], choice: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Per-device send load: each (s, t) message weighted, routed in its embedding."""
    n = embs[0].n
    load = np.zeros(n)
    for e, em in enumerate(embs):
        for t in range(n):
            w = weight[:, t] * (choice[:, t] == e)
            if not w.any():
                continue
            cur = np.arange(n)
            for _ in range(LMAX):
                nxt = em.NH[cur, t]
                m = nxt != cur
                if not m.any():
                    break
                np.add.at(load, cur[m], w[m])
                cur = nxt
    return load


def multicast_tx(embs, choice, rng, n_dev):
    """Mean transmissions per spike, K_SYN uniform random neuron targets per neuron;
    each synapse routed in the embedding `choice[src_dev, tgt_dev]`; packets split
    where next hops diverge, and are separate per embedding."""
    n_neu = n_dev * PER_DEV
    pre = np.repeat(np.arange(n_neu), K_SYN)
    tgt = rng.integers(0, n_neu - 1, size=pre.size)
    tgt += tgt >= pre
    s, t = pre // PER_DEV, tgt // PER_DEV
    e = choice[s, t]
    paths = np.full((pre.size, LMAX), -1, dtype=np.int64)
    paths[:, 0] = s
    hops = np.zeros(pre.size, dtype=np.int64)
    cur = s.copy()
    NHs = np.stack([em.NH for em in embs])
    for h in range(1, LMAX):
        nxt = NHs[e, cur, t]
        m = nxt != cur
        if not m.any():
            break
        paths[m, h] = nxt[m]
        hops[m] = h
        cur = np.where(m, nxt, cur)
    tx = 0
    hsh = (pre.astype(np.int64) * 8 + e) * HASH_MUL + paths[:, 0]
    for lvl in range(int(hops.max())):
        sel = hops > lvl
        hl = hsh[sel] * HASH_MUL + paths[sel, lvl + 1]
        tx += np.unique(hl).size
        hsh[sel] = hl
    return tx / n_neu, hops.sum() / n_neu


def delaunay_ok(net: Net, coords: dict, root: int, rng) -> tuple[int, int]:
    nbrs, _ = p7b.tree_of(net.adj, root)
    emb = p7b.Emb(coords, nbrs)
    n_in = n_bad = 0
    for v in range(emb.n):
        for fn in (p7b.sample_radial, p7b.sample_bisector):
            Y = fn(emb, v, rng, 100)
            if len(Y):
                a, b, _ = p7b.violations(emb, v, Y)
                n_in += a
                n_bad += b
    return n_in, n_bad


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    rows = []
    for gname, g in (("mesh1k", mesh_graph(1_000, SEED)), ("hk1k", hk_graph(1_000, SEED))):
        t0 = time.perf_counter()
        net = Net(g)
        adj = from_networkx(g).adj
        roots, all_coords = pick_roots(net, adj, KMAX)
        embs = []
        for r, c in zip(roots, all_coords, strict=True):
            em = Emb(net, c)
            n_in, n_bad = delaunay_ok(net, c, r, np.random.default_rng(SEED))
            em.delaunay = (n_in, n_bad)
            embs.append(em)
            print(
                f"{gname}: root {r} (ecc {net.hops[r].max()}, degree {len(adj[r])}) "
                f"max radius {em.max_radius:.1f}, greedy delivery "
                f"{em.ok[~np.eye(net.n, dtype=bool)].mean():.4f}, "
                f"Delaunay violations {n_bad}/{n_in}"
            )
        sp = net.hops.astype(float)
        off = ~np.eye(net.n, dtype=bool)
        wl = np.exp(-net.hops / LAMBDA) * off
        traffic = {"uniform": off.astype(float), "local": wl / wl.sum() * off.sum()}
        bc = nx.betweenness_centrality(g, normalized=False)
        sp_load = np.array([2 * bc[i] for i in range(net.n)]) + (net.n - 1)
        rng = np.random.default_rng(SEED)
        mean_deg = float(np.mean([len(adj[i]) for i in adj]))
        for k in range(1, KMAX + 1):
            Hs = np.stack([em.H for em in embs[:k]])  # (k, n, n)
            for policy in ("best", "random") if k > 1 else ("best",):
                if policy == "best":
                    noise = rng.random(Hs.shape) * 0.1  # random tie-break
                    choice = (Hs + noise).argmin(0)
                else:
                    choice = rng.integers(0, k, size=(net.n, net.n))
                hop = np.take_along_axis(Hs, choice[None], 0)[0]
                tx, uni = multicast_tx(embs[:k], choice, rng, net.n)
                for tname, w in traffic.items():
                    load = unicast_load(embs[:k], choice, w)
                    row = {
                        "graph": gname,
                        "k": k,
                        "policy": policy,
                        "traffic": tname,
                        "hops_mean": float((hop * w)[off].sum() / w[off].sum()),
                        "hops_p99": float(np.percentile(hop[off], 99)),
                        "hops_max": int(hop[off].max()),
                        "stretch": float((hop[off] / sp[off]).mean()),
                        "hot_over_mean": float(load.max() / load.mean()),
                        "top1pct_share": float(np.sort(load)[-net.n // 100 :].sum() / load.sum()),
                        "sp_hot_over_mean": float(sp_load.max() / sp_load.mean()),
                        "tx_per_spike_mc": tx,
                        "unicast_per_spike": uni,
                        "state_floats_per_device": 3 * k * mean_deg,
                    }
                    rows.append(row)
                    print(
                        f"  k={k} {policy:6s} {tname:7s}: hops {row['hops_mean']:.2f} (p99 "
                        f"{row['hops_p99']:.0f}) stretch {row['stretch']:.3f} | hot/mean "
                        f"{row['hot_over_mean']:.1f} (shortest-path "
                        f"{row['sp_hot_over_mean']:.1f}) top1% {row['top1pct_share']:.1%} | "
                        f"mc tx/spike {tx:.0f} (unicast {uni:.0f})"
                    )
        print(f"  ({time.perf_counter() - t0:.0f}s)")
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "phase7f_multi_embedding.csv", index=False)


if __name__ == "__main__":
    main()
