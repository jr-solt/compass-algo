"""Phase 7i: compact path labels instead of coordinates in packet headers.

Correction to 7h: the s3d-ada embedding is already locally reproducible.
`_sphere_points(k, dim, seed)` is seeded by (seed, k), and a child's position
depends only on its parent's position, its grandparent's position (to orient the
code), the parent's child count, the child's index, and the edge length
2 * max(ell(tdeg parent), ell(tdeg child)). So any router can rebuild a device's
exact coordinates by replaying its BFS path from the root - no embedding change.

Label (bits, prefix-free; a second variant Huffman-codes the child counts with one
table shared by all routers, built from how often each count occurs):
    6-bit depth L,
    for each level i = 0..L-1: gamma(c_i + 1) then ceil(log2 c_i) bits of child index,
    gamma(c_L + 1) for the target's own child count (its edge length needs it),
    4-bit local neuron index (the device delivers by index, no sub-cell point).
c_i = child count of the i-th node on the root->target path; gamma = Elias gamma.

Checks: (1) decoded coordinates are bit-identical to sarkar_nd_coords for every
device; (2) greedy delivery with decoded coordinates is 100% for all synapses;
(3) label sizes; (4) bits x hops per spike vs 40-bit AER on the same tree (7h
metric) and vs 7h's lossless fixed-point; (5) router cost: decode time and the
shared sphere-code table (identical on every device, independent of wiring).

Graphs: mesh1k, hk1k (as 7h), plus hk32k for label growth with size.

Run: uv run python experiments/phase7i_path_labels.py
Results: results/phase7i_path_labels.csv
"""

from __future__ import annotations

import heapq
import math
import time
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import phase7c_point_learning as p7c  # sibling experiment modules
import phase7e_routed_learning as p7e
import phase7h_packet_size as p7h

from compass.embedding import sarkar_nd_coords
from compass.embedding.sarkar import (
    _approx_center,
    _bfs_tree,
    _ideal_polygon_radius,
    _min_angle,
    _mobius_add,
    _rotation_to,
    _sphere_points,
)
from compass.graph import from_networkx

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
SEED = 42
DIM = 3
MAX_NORM = 1.0 - 1e-12


def gamma_bits(n: int) -> int:
    return 2 * int(math.floor(math.log2(n))) + 1


def huffman_lengths(freq: Counter) -> dict[int, int]:
    """Code length per symbol of a Huffman code for `freq`."""
    heap = [[w, i, [s]] for i, (s, w) in enumerate(freq.items())]
    if len(heap) == 1:
        return {heap[0][2][0]: 1}
    depth = dict.fromkeys(freq, 0)
    heapq.heapify(heap)
    tie = len(heap)
    while len(heap) > 1:
        lo, hi = heapq.heappop(heap), heapq.heappop(heap)
        for sym in lo[2] + hi[2]:
            depth[sym] += 1
        heapq.heappush(heap, [lo[0] + hi[0], tie, lo[2] + hi[2]])
        tie += 1
    return depth


def huffman_label_bits(labels: dict) -> dict:
    """Same labels with child counts Huffman-coded by a table shared by all routers
    (built from how often each count appears in labels; indices unchanged)."""
    freq = Counter(c for counts, _, _ in labels.values() for c in counts)
    L = huffman_lengths(freq)
    out = {}
    for v, (counts, idx, _) in labels.items():
        ib = sum(max(0, math.ceil(math.log2(counts[k]))) for k in range(len(idx)))
        out[v] = 6 + 4 + ib + sum(L[c] for c in counts)
    return out


class Codebook:
    """What every router shares: sphere codes and ell values per fan-out k."""

    def __init__(self):
        self.codes: dict[int, np.ndarray] = {}
        self.ells: dict[int, float] = {}

    def code(self, k: int) -> np.ndarray:
        if k not in self.codes:
            self.codes[k] = _sphere_points(k, DIM, SEED)
        return self.codes[k]

    def ell(self, tdeg: int) -> float:
        if tdeg < 2:
            return 0.0
        if tdeg not in self.ells:
            theta = _min_angle(self.code(tdeg))
            self.ells[tdeg] = _ideal_polygon_radius(2.0 * math.pi / theta)
        return self.ells[tdeg]

    def floats(self) -> int:
        return sum(c.size for c in self.codes.values()) + len(self.ells)


def decode(counts: list[int], idx: list[int], cb: Codebook) -> np.ndarray:
    """Replay sarkar_nd_coords (adaptive) along one root->target path.

    counts[i] = child count of path node i (counts[-1] = target's own),
    idx[i] = position of path node i+1 in node i's child list."""
    z_par = None
    z = np.zeros(DIM)
    for i, j in enumerate(idx):
        c = counts[i]
        if i == 0:
            dirs = cb.code(c)
            tdeg_u = c
        else:
            w_parent = _mobius_add(-z, z_par)
            nrm = np.linalg.norm(w_parent)
            if nrm < 1e-15:
                p_hat = np.zeros(DIM)
                p_hat[0] = 1.0
            else:
                p_hat = w_parent / nrm
            pts = cb.code(c + 1)
            dirs = pts[1:] @ _rotation_to(pts[0], p_hat).T
            tdeg_u = c + 1
        tdeg_child = counts[i + 1] + 1
        tau = 2.0 * max(cb.ell(tdeg_u), cb.ell(tdeg_child))
        p = _mobius_add(z, math.tanh(tau / 2.0) * dirs[j])
        n = float(np.linalg.norm(p))
        if n >= MAX_NORM:
            p = p * (MAX_NORM / n)
        z_par, z = z, p
    return z


def label_cost(paths, hops, pre, n_neurons, lab_bits):
    """Bits x hops per spike when each branch carries its own targets' labels, and
    40-bit AER on the same multicast tree."""
    total, tx = 0.0, 0
    h = pre.astype(np.int64) * p7e.HASH_MUL + paths[:, 0]
    for lvl in range(int(hops.max())):
        sel = hops > lvl
        hl = h[sel] * p7e.HASH_MUL + paths[sel, lvl + 1]
        n_branch = np.unique(hl).size
        tx += n_branch
        total += n_branch * p7h.HEADER + lab_bits[sel].sum()
        h[sel] = hl
    return total / n_neurons, tx * p7h.AER_BITS / n_neurons


def labels_for(adj: dict):
    root = _approx_center(adj)
    children, parent, order = _bfs_tree(adj, root)
    pos_in = {c: i for u in order for i, c in enumerate(children[u])}
    out = {}
    for v in order:
        path = [v]
        while parent[path[-1]] is not None:
            path.append(parent[path[-1]])
        path.reverse()
        counts = [len(children[u]) for u in path]
        idx = [pos_in[u] for u in path[1:]]
        bits = 6 + 4 + gamma_bits(counts[-1] + 1)
        for i in range(len(idx)):
            bits += gamma_bits(counts[i] + 1) + max(0, math.ceil(math.log2(counts[i])))
        out[v] = (counts, idx, bits)
    return out, root


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    rows = []
    graphs = {
        "mesh1k": None,
        "hk1k": None,
        "hk32k": nx.powerlaw_cluster_graph(32_000, 2, 0.3, seed=SEED),
    }
    for gname, g in graphs.items():
        t0 = time.perf_counter()
        if gname in ("mesh1k", "hk1k"):
            w_ = p7h.world_for(gname)
            adj = w_.net.adj
        else:
            adj = from_networkx(g).adj
            w_ = None
        ref = sarkar_nd_coords(adj, dim=DIM, seed=SEED, adaptive=True)
        labels, root = labels_for(adj)
        cb = Codebook()
        t1 = time.perf_counter()
        nodes = list(adj) if len(adj) <= 1_000 else list(range(0, len(adj), 16))
        exact = 0
        for v in nodes:
            counts, idx, _ = labels[v]
            exact += bool(np.array_equal(decode(counts, idx, cb), ref[v]))
        dec_us = (time.perf_counter() - t1) / len(nodes) * 1e6
        bits = np.array([labels[v][2] for v in adj])
        hbits_d = huffman_label_bits(labels)
        hbits = np.array([hbits_d[v] for v in adj])
        depth = np.array([len(labels[v][1]) for v in adj])
        row = {
            "graph": gname,
            "nodes": len(adj),
            "decoded_bit_identical": exact,
            "decoded_checked": len(nodes),
            "label_bits_mean": float(bits.mean()),
            "label_bits_p99": float(np.percentile(bits, 99)),
            "label_bits_max": int(bits.max()),
            "label_bits_huffman_mean": float(hbits.mean()),
            "label_bits_huffman_max": int(hbits.max()),
            "depth_max": int(depth.max()),
            "decode_us_python": dec_us,
            "codebook_floats": cb.floats(),
            "codebook_fanouts": len(cb.codes),
        }
        print(
            f"\n=== {gname}: {len(adj)} nodes, decoded bit-identical {exact}/{len(nodes)}, "
            f"label bits mean {bits.mean():.1f} p99 {row['label_bits_p99']:.0f} max "
            f"{bits.max()} (depth max {depth.max()}); Huffman-coded counts: mean "
            f"{hbits.mean():.1f} max {hbits.max()} | decode {dec_us:.0f} us/label (Python), "
            f"codebook {cb.floats()} floats over {len(cb.codes)} fan-outs "
            f"({time.perf_counter() - t0:.0f}s)"
        )
        if w_ is not None:
            # greedy delivery on decoded coordinates, bit-hop cost vs AER and 7h
            assert all(np.array_equal(ref[v], w_.net.coords[v]) for v in adj)
            rng = np.random.default_rng(SEED)
            N = w_.N
            pre = np.repeat(np.arange(N), p7c.K)
            t = rng.integers(0, N - 1, size=N * p7c.K)
            tgt = t + (t >= pre)
            Xdec = np.stack([decode(*labels[v][:2], cb) for v in range(w_.n_dev)])
            tdev = w_.dev_of[tgt]
            paths, hops = p7e.route(w_, w_.dev_of[pre], Xdec[tdev])
            land = paths[np.arange(len(pre)), hops]
            ok = float((land == tdev).mean())

            lab_cost, aer_cost = label_cost(paths, hops, pre, N, bits[tdev])
            hlab_cost, _ = label_cost(paths, hops, pre, N, hbits[tdev])
            lab_bits = hbits[tdev]
            fixed_bits = 144 if gname == "mesh1k" else 96
            fx_cost, _, _ = p7h.bit_hops(paths, hops, pre, N, fixed_bits)
            first_pkt = (p7h.HEADER + lab_bits.reshape(-1, p7c.K).sum(1)) / 8
            row.update(
                {
                    "greedy_delivery_decoded": ok,
                    "bit_hops_labels": lab_cost,
                    "bit_hops_aer": aer_cost,
                    "bit_hops_fixed_lossless": fx_cost,
                    "labels_vs_aer": lab_cost / aer_cost,
                    "bit_hops_labels_huffman": hlab_cost,
                    "labels_huffman_vs_aer": hlab_cost / aer_cost,
                    "fixed_vs_aer": fx_cost / aer_cost,
                    "first_packet_bytes_mean": float(first_pkt.mean()),
                    "first_packet_bytes_max": float(first_pkt.max()),
                }
            )
            print(
                f"  greedy delivery on decoded coords {ok:.5f} | bit-hops/spike: labels "
                f"{lab_cost / 8 / 1024:.2f} KiB (x{lab_cost / aer_cost:.2f} AER), Huffman "
                f"{hlab_cost / 8 / 1024:.2f} KiB (x{hlab_cost / aer_cost:.2f}), fixed-"
                f"{fixed_bits // 3} {fx_cost / 8 / 1024:.2f} KiB (x{fx_cost / aer_cost:.2f}), "
                f"AER {aer_cost / 8 / 1024:.2f} KiB | first packet (Huffman) "
                f"{first_pkt.mean():.0f} B "
                f"mean, {first_pkt.max():.0f} B max (K = {p7c.K})"
            )
        rows.append(row)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "phase7i_path_labels.csv", index=False)


if __name__ == "__main__":
    main()
