"""Phase 7a: a neural network whose synapses are greedy routes - routing stats only.

Idea (user, 2026-12-11): a network of devices that *is* a neural network. No
per-device routing tables: every device knows only its neighbors' S3D coordinates;
a synapse is stored at the presynaptic side as (target address, weight), and a
spike reaches its target by memoryless strict greedy forwarding. Rewiring a
synapse = changing one stored address.

Setup: 1,000 devices x 10 neurons = 10,000 neurons, 100 outgoing synapses each
(1M synapses). Two device networks, both embedded with s3d-ada (3D Poincare ball,
adaptive edge lengths - the Phase 6e configuration):
  * mesh  - 2D random geometric graph (IoT / wireless-mesh style), avg degree ~10
  * hk    - Holme-Kim scale-free graph (internet-like), the hk1k of earlier phases
Two wiring rules:
  * random - targets uniform over all neurons
  * local  - target device drawn with p ~ exp(-hops/1.5), then a random neuron on it
            (brain-like: most connections are short)

Questions (no learning yet):
  Q1 delivery + latency: does every synapse deliver, in how many hops, what stretch?
  Q2 traffic: transmissions per spike as unicast vs table-free geometric multicast
     (packet carries its target list and splits where next hops diverge), and how
     unevenly that load falls on devices (hub / near-root hotspots).
  Q3 state: routing entries a table-based design (SpiNNaker-style multicast) would
     need, vs zero here.
  Q4 point addressing ("what moving a synapse's target costs"): if a synapse targets
     a *point* rather than a device, does greedy deliver to the device nearest that
     point? Measured for points displaced delta from a device.

Run: uv run python experiments/phase7a_neural_overlay.py
Results: results/phase7a_neural_overlay.csv (+ printed summary)
"""

from __future__ import annotations

import math
import random
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import shortest_path

from compass.embedding import sarkar_nd_coords
from compass.graph import from_networkx
from compass.routing import greedy_strict

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
SEED = 42
N_DEV = 1_000
PER_DEV = 10
FANOUT = 100
LAMBDA = 1.5
DELTAS = (0.05, 0.25, 1.0, 2.0, 4.0)
N_POINT_TRIALS = 2_000


# ------------------------------------------------------------------ substrates


def mesh_graph(n: int, seed: int) -> nx.Graph:
    r = math.sqrt(10.0 / (math.pi * n))  # expected degree ~10 in the unit square
    g = nx.random_geometric_graph(n, r, seed=seed)
    g = g.subgraph(max(nx.connected_components(g), key=len)).copy()
    return nx.convert_node_labels_to_integers(g)


def hk_graph(n: int, seed: int) -> nx.Graph:
    return nx.powerlaw_cluster_graph(n, 2, 0.3, seed=seed)


# ------------------------------------------------------------- vector routing


class Net:
    """Devices, S3D coordinates, and a vectorized strict-greedy router.

    Strict greedy is deterministic in (current device, target point), so routing
    every source toward one target at once is exactly what each device would
    decide locally - no global knowledge is used to *forward*, only to measure.
    """

    def __init__(self, g: nx.Graph):
        self.g = g
        self.n = g.number_of_nodes()
        sub = from_networkx(g)
        self.adj = sub.adj
        coords = sarkar_nd_coords(sub.adj, dim=3, seed=SEED, adaptive=True)
        self.coords = coords
        self.X = np.stack([coords[i] for i in range(self.n)])
        self.sq = (self.X**2).sum(1)
        self.den = 1.0 - self.sq
        deg = max(len(self.adj[i]) for i in range(self.n))
        nb = np.tile(np.arange(self.n)[:, None], (1, deg))  # pad with self
        for i in range(self.n):
            ns = list(self.adj[i])
            nb[i, : len(ns)] = ns
        self.nb = nb
        self.max_radius = float(2 * np.arctanh(np.sqrt(self.sq.max())))
        a = nx.to_scipy_sparse_array(g, nodelist=range(self.n))
        self.hops = shortest_path(a, unweighted=True, directed=False).astype(np.int32)
        self._nh = None

    def key(self, y: np.ndarray) -> np.ndarray:
        """Monotone in hyperbolic distance to point y (for fixed y)."""
        return ((self.X - y) ** 2).sum(1) / self.den

    def next_hop(self, y: np.ndarray) -> np.ndarray:
        """Each device's strict-greedy next hop toward point y (self = stop)."""
        k = self.key(y)
        nk = k[self.nb]
        j = nk.argmin(1)
        best = self.nb[np.arange(self.n), j]
        stop = ~(nk[np.arange(self.n), j] < k)
        best[stop] = np.arange(self.n)[stop]
        return best

    def nh_matrix(self) -> np.ndarray:
        """NH[cur, t] = next hop from cur toward device t."""
        if self._nh is None:
            self._nh = np.stack([self.next_hop(self.X[t]) for t in range(self.n)], 1)
        return self._nh

    def all_routes_to(self, t: int, nh_col: np.ndarray):
        """Hop count and landing device for every source routed to device t."""
        cur = np.arange(self.n)
        hops = np.zeros(self.n, dtype=np.int32)
        for _ in range(4 * self.n):
            nxt = nh_col[cur]
            moving = nxt != cur
            if not moving.any():
                break
            hops += moving
            cur = nxt
        return hops, cur


# ------------------------------------------------------------------ wiring


def wire(net: Net, rule: str, rng: np.random.Generator) -> np.ndarray:
    """Synapse targets as an (N_neurons, FANOUT) array of neuron ids."""
    n_neu = net.n * PER_DEV
    dev_of = np.arange(n_neu) // PER_DEV
    if rule == "random":
        tgt = rng.integers(0, n_neu - 1, size=(n_neu, FANOUT))
        tgt += tgt >= np.arange(n_neu)[:, None]  # no self-synapse
        return tgt
    w = np.exp(-net.hops / LAMBDA)
    p = w / w.sum(1, keepdims=True)
    cdf = np.cumsum(p, 1)
    tgt = np.empty((n_neu, FANOUT), dtype=np.int64)
    for i in range(n_neu):
        u = rng.random(FANOUT)
        tdev = np.minimum(np.searchsorted(cdf[dev_of[i]], u), net.n - 1)
        t = tdev * PER_DEV + rng.integers(0, PER_DEV, size=FANOUT)
        same = t == i
        t[same] = tdev[same] * PER_DEV + (t[same] - tdev[same] * PER_DEV + 1) % PER_DEV
        tgt[i] = t
    return tgt


# --------------------------------------------------------------- measurement


def gini(x: np.ndarray) -> float:
    x = np.sort(x.astype(float))
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))


def multicast_cost(src_dev: int, tdevs: np.ndarray, nh: np.ndarray, load: np.ndarray):
    """Geometric multicast: one packet per (node, next-hop) group of targets.

    Returns (transmissions, routing-table entries a table-based design would need
    for this source = distinct devices that forward it)."""
    tx = 0
    forwarders = set()
    stack = [(src_dev, np.unique(tdevs))]
    while stack:
        node, ts = stack.pop()
        ts = ts[ts != node]  # delivered here
        if ts.size == 0:
            continue
        hops = nh[node, ts]
        forwarders.add(node)
        for h in np.unique(hops):
            tx += 1
            load[node] += 1
            stack.append((int(h), ts[hops == h]))
    return tx, len(forwarders)


def point_addressing(net: Net, rng: np.random.Generator, delta: float):
    """Route to a point displaced `delta` from a random device; compare landing."""
    rows = []
    for _ in range(N_POINT_TRIALS):
        anchor = int(rng.integers(net.n))
        x = net.X[anchor]
        v = rng.normal(size=3)
        v *= math.tanh(delta / 2) / np.linalg.norm(v)
        xy, xx, yy = x @ v, x @ x, v @ v
        y = ((1 + 2 * xy + yy) * x + (1 - xx) * v) / (1 + 2 * xy + xx * yy)  # x (+) v
        k = net.key(y)
        nearest = int(k.argmin())
        nh = net.next_hop(y)
        cur = int(rng.integers(net.n))
        steps = 0
        while nh[cur] != cur:
            cur = int(nh[cur])
            steps += 1

        def d(i, k=k, y=y):
            return math.acosh(1 + 2 * k[i] / (1 - y @ y))

        rows.append(
            {
                "delta": delta,
                "hit_nearest": cur == nearest,
                "hit_anchor": cur == anchor,
                "anchor_is_nearest": anchor == nearest,
                "excess": d(cur) - d(nearest),
                "hops": steps,
            }
        )
    return rows


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    rows, point_rows = [], []
    for gname, g in (("mesh", mesh_graph(N_DEV, SEED)), ("hk", hk_graph(N_DEV, SEED))):
        t0 = time.perf_counter()
        net = Net(g)
        nh = net.nh_matrix()
        degs = np.array([len(net.adj[i]) for i in range(net.n)])
        print(
            f"\n=== {gname}: {net.n} devices, {g.number_of_edges()} links, "
            f"deg mean {degs.mean():.1f} max {degs.max()}, diameter {net.hops.max()}, "
            f"max radius {net.max_radius:.1f}  ({time.perf_counter() - t0:.1f}s) ==="
        )

        # sanity: vectorized router == the repo's greedy_strict on 200 pairs
        prng = random.Random(SEED)

        def cd(a, b):
            return float(((a - b) ** 2).sum() / (1 - a @ a) / (1 - b @ b))

        for _ in range(200):
            s, t = prng.sample(range(net.n), 2)
            ref = greedy_strict(net.adj, net.coords, s, t, cd)
            h, land = net.all_routes_to(t, nh[:, t])
            assert ref.success == (land[s] == t), (s, t)
            if ref.success:
                assert len(ref.path) - 1 == h[s], (s, t)

        # Q1: device-pair delivery, hops, stretch (all 1M ordered pairs)
        H = np.zeros((net.n, net.n), dtype=np.int32)
        ok = np.zeros((net.n, net.n), dtype=bool)
        for t in range(net.n):
            H[:, t], land = net.all_routes_to(t, nh[:, t])
            ok[:, t] = land == t
        off = ~np.eye(net.n, dtype=bool)
        pair_success = ok[off].mean()
        stretch = (H[off & ok] / net.hops[off & ok]).mean()

        rng = np.random.default_rng(SEED)
        for rule in ("random", "local"):
            tgt = wire(net, rule, rng)
            n_neu = tgt.shape[0]
            sdev = np.repeat(np.arange(n_neu) // PER_DEV, FANOUT)
            tdev = tgt.ravel() // PER_DEV
            syn_ok = ok[sdev, tdev] | (sdev == tdev)
            syn_hops = H[sdev, tdev] * (sdev != tdev)
            syn_short = net.hops[sdev, tdev]

            # Q2 unicast load: each synapse's packet is sent by every device on its path
            uni_load = np.zeros(net.n)
            pair_count = np.zeros((net.n, net.n))
            np.add.at(pair_count, (sdev, tdev), 1)
            for t in range(net.n):
                w = pair_count[:, t]
                if not w.any():
                    continue
                cur = np.arange(net.n)
                for _ in range(net.hops.max() * 4 + 10):
                    nxt = nh[cur, t]
                    moving = nxt != cur
                    if not moving.any():
                        break
                    np.add.at(uni_load, cur[moving], w[moving])
                    cur = nxt
            # Q2/Q3 multicast load + table entries
            mc_load = np.zeros(net.n)
            mc_tx = np.empty(n_neu)
            entries = np.empty(n_neu)
            for i in range(n_neu):
                mc_tx[i], entries[i] = multicast_cost(i // PER_DEV, tgt[i] // PER_DEV, nh, mc_load)
            # per-device table entries (one per source neuron forwarded) ~ entries summed
            row = {
                "graph": gname,
                "wiring": rule,
                "devices": net.n,
                "neurons": n_neu,
                "synapses": n_neu * FANOUT,
                "max_radius": net.max_radius,
                "pair_delivery": pair_success,
                "pair_stretch": stretch,
                "syn_delivery": syn_ok.mean(),
                "syn_same_device": (sdev == tdev).mean(),
                "syn_hops_mean": syn_hops.mean(),
                "syn_hops_p99": float(np.percentile(syn_hops, 99)),
                "syn_hops_max": int(syn_hops.max()),
                "syn_shortest_mean": syn_short.mean(),
                "tx_per_spike_unicast": syn_hops.sum() / n_neu,
                "tx_per_spike_multicast": mc_tx.mean(),
                "multicast_saving": 1 - mc_tx.sum() / syn_hops.sum(),
                "load_max_over_mean_uni": uni_load.max() / uni_load.mean(),
                "load_max_over_mean_mc": mc_load.max() / mc_load.mean(),
                "load_gini_mc": gini(mc_load),
                "top1pct_share_mc": np.sort(mc_load)[-net.n // 100 :].sum() / mc_load.sum(),
                "hot_dev_degree": int(degs[mc_load.argmax()]),
                "hot_dev_radius": float(2 * np.arctanh(np.sqrt(net.sq[mc_load.argmax()]))),
                "table_entries_total": entries.sum(),
                "table_entries_per_device_mean": entries.sum() / net.n,
                "geo_state_per_device_floats": 3 * degs.mean(),
            }
            rows.append(row)
            print(f"\n-- {gname}/{rule} --")
            for k, v in row.items():
                if k in ("graph", "wiring"):
                    continue
                print(f"  {k:32s} {v:,.4g}" if isinstance(v, float) else f"  {k:32s} {v:,}")

        # Q4 point addressing
        prng2 = np.random.default_rng(SEED + 1)
        for delta in DELTAS:
            pr = point_addressing(net, prng2, delta)
            for r in pr:
                r["graph"] = gname
            point_rows += pr
        pdf = pd.DataFrame([r for r in point_rows if r["graph"] == gname])
        print(f"\n-- {gname}: point addressing (target = device moved by delta) --")
        print(
            pdf.groupby("delta")
            .agg(
                hit_nearest=("hit_nearest", "mean"),
                hit_anchor=("hit_anchor", "mean"),
                anchor_still_nearest=("anchor_is_nearest", "mean"),
                excess_mean=("excess", "mean"),
                excess_p99=("excess", lambda s: s.quantile(0.99)),
                hops=("hops", "mean"),
            )
            .round(3)
            .to_string()
        )

        # Q4b: arbitrary points (uniform direction, radius up to max+2), and
        # Q2b: is the hotspot the embedding's fault? unicast load vs shortest paths
        hits = 0
        for _ in range(N_POINT_TRIALS):
            v = prng2.normal(size=3)
            y = v / np.linalg.norm(v) * math.tanh(prng2.uniform(0, net.max_radius + 2) / 2)
            nhp, cur = net.next_hop(y), int(prng2.integers(net.n))
            while nhp[cur] != cur:
                cur = int(nhp[cur])
            hits += cur == int(net.key(y).argmin())
        gl = np.zeros(net.n)
        for t in range(net.n):
            cur = np.arange(net.n)
            while True:
                nxt = nh[cur, t]
                m = nxt != cur
                if not m.any():
                    break
                np.add.at(gl, cur[m], 1)
                cur = nxt
        bc = nx.betweenness_centrality(g, normalized=False)
        sp = np.array([2 * bc[i] for i in range(net.n)]) + (net.n - 1)
        print(
            f"\n-- {gname}: arbitrary points -> nearest device {hits}/{N_POINT_TRIALS}; "
            f"all-pairs unicast load max/mean greedy {gl.max() / gl.mean():.1f} vs "
            f"shortest-path {sp.max() / sp.mean():.1f} --"
        )

    pd.DataFrame(rows).to_csv(RESULTS_DIR / "phase7a_neural_overlay.csv", index=False)
    pd.DataFrame(point_rows).to_csv(RESULTS_DIR / "phase7a_point_addressing.csv", index=False)


if __name__ == "__main__":
    main()
