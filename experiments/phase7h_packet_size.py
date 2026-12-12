"""Phase 7h: packet size - do target coordinates in headers kill it?

Table-free multicast (7a) puts every target's address in the packet; routers split
it where next hops diverge, each branch carrying only its own targets. SpiNNaker-style
AER instead sends one fixed 40-bit packet (8-bit header + 32-bit source key) per
transmission and keeps the fan-out in routing tables. So the trade is header bits
against routing state.

Address encodings tested (a target = one neuron's point, i.e. its device coordinate
plus the 0.05 sub-cell offset):
  * float64 ball coordinates (3 x 64 = 192 bits), the 7a-7g baseline;
  * float32 (96 bits);
  * fixed-point ball coordinates, b bits per axis (3b bits), b = 16 .. 56;
A quantized address is correct only if greedy routing on the quantized point still
lands on the right device *and* the device picks the right local neuron (devices
keep their own coordinates at float64). Also reported, not implemented: the size of
a tree-path label (child index per BFS level + 4-bit local neuron index) - roughly
the information an address needs; turning it back into coordinates on the fly would
need an embedding whose sphere codes are locally reproducible (today's draw from one
sequential RNG).

Cost metric: bits x hops per spike. For each neuron's K = 20 synapses (random wiring
and 7a local wiring), sum over the multicast tree's transmissions of
    HEADER + (targets carried on that branch) x address bits,
versus 40 bits per transmission for a table-based (SpiNNaker-style) multicast on the
same tree. Graphs: mesh1k (max radius 27.1) and hk1k (12.2).

Run: uv run python experiments/phase7h_packet_size.py
Results: results/phase7h_packet_size.csv
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import phase7c_point_learning as p7c  # sibling experiment modules
import phase7e_routed_learning as p7e
from phase7a_neural_overlay import Net, hk_graph

from compass.embedding.sarkar import _approx_center, _bfs_tree

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
SEED = 42
K = p7c.K
HEADER = 32  # type, embedding id, target count, ttl
AER_BITS = 40  # SpiNNaker packet: 8-bit header + 32-bit routing key
FIXED_BITS = (16, 24, 32, 40, 44, 48, 52, 56)
LAMBDA = 1.5


def world_for(gname: str) -> p7c.World:
    w_ = p7c.World(p7c.SEED + 1)
    if gname == "hk1k":  # swap the substrate, keep World's neuron machinery
        w_.net = Net(hk_graph(1_000, SEED))
        w_.n_dev = w_.net.n
        w_.N = w_.n_dev * p7c.PER_DEV
        w_.dev_of = np.repeat(np.arange(w_.n_dev), p7c.PER_DEV)
        X = w_.net.X
        off = p7c.unit(np.random.default_rng(SEED), w_.N) * np.tanh(0.05 / 2)
        w_.NP = p7c.clamp(p7c.mobius_add(X[w_.dev_of], off))
        w_.np_den = 1 - (w_.NP**2).sum(1)
    return w_


def quantize(P: np.ndarray, enc: str) -> np.ndarray:
    if enc == "float64":
        return P
    if enc == "float32":
        return P.astype(np.float32).astype(np.float64)
    b = int(enc.split("-")[1])
    s = 2.0 ** (b - 1)
    return np.clip(np.round(P * s), -s, s - 1) / s


def deliver(w_: p7c.World, src_dev: np.ndarray, P: np.ndarray):
    paths, hops = p7e.route(w_, src_dev, P)
    land = paths[np.arange(len(P)), hops]
    cand = land[:, None] * p7c.PER_DEV + np.arange(p7c.PER_DEV)[None]
    nk = ((P[:, None, :] - w_.NP[cand]) ** 2).sum(-1) / w_.np_den[cand]
    return paths, hops, cand[np.arange(len(P)), nk.argmin(1)]


def bit_hops(paths, hops, owner, n_neurons, addr_bits):
    """Per-spike bits x hops of table-free multicast, and of 40-bit AER on the same
    tree (one fixed packet per transmission)."""
    total = 0.0
    tx = 0
    h = owner.astype(np.int64) * p7e.HASH_MUL + paths[:, 0]
    for lvl in range(int(hops.max())):
        sel = hops > lvl
        if not sel.any():
            break
        hl = h[sel] * p7e.HASH_MUL + paths[sel, lvl + 1]
        _, counts = np.unique(hl, return_counts=True)
        tx += counts.size
        total += counts.size * HEADER + counts.sum() * addr_bits
        h[sel] = hl
    return total / n_neurons, tx * AER_BITS / n_neurons, tx / n_neurons


def path_label_bits(w_: p7c.World) -> np.ndarray:
    """Bits to name each device by its tree path: sum over ancestors of
    ceil(log2(#children)), + 6 bits of depth + 4 bits local neuron index."""
    adj = w_.net.adj
    root = _approx_center(adj)
    children, parent, order = _bfs_tree(adj, root)
    bits = np.zeros(w_.n_dev)
    depth = np.zeros(w_.n_dev)
    for v in order[1:]:
        p = parent[v]
        bits[v] = bits[p] + max(1, int(np.ceil(np.log2(max(len(children[p]), 1)))))
        depth[v] = depth[p] + 1
    return bits + 6 + 4, depth


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    rows = []
    for gname in ("mesh1k", "hk1k"):
        w_ = world_for(gname)
        rng = np.random.default_rng(SEED)
        N = w_.N
        pre = np.repeat(np.arange(N), K)
        lbits, depth = path_label_bits(w_)
        wirings = {}
        t = rng.integers(0, N - 1, size=N * K)
        wirings["random"] = t + (t >= pre)
        wl = np.exp(-w_.net.hops / LAMBDA)
        cdf = np.cumsum(wl / wl.sum(1, keepdims=True), 1)
        sd = w_.dev_of[pre]
        tdev = np.minimum((cdf[sd] < rng.random(len(pre))[:, None]).sum(1), w_.n_dev - 1)
        loc = tdev * p7c.PER_DEV + rng.integers(0, p7c.PER_DEV, len(pre))
        loc[loc == pre] = (loc[loc == pre] // p7c.PER_DEV) * p7c.PER_DEV + (
            (loc[loc == pre] + 1) % p7c.PER_DEV
        )
        wirings["local"] = loc
        print(
            f"\n=== {gname}: max radius {w_.net.max_radius:.1f}, tree depth max "
            f"{int(depth.max())}, path-label bits mean {lbits.mean():.1f} max {lbits.max():.0f}"
        )
        for wname, tgt in wirings.items():
            P = w_.NP[tgt]
            ref_paths, ref_hops, ref_post = deliver(w_, w_.dev_of[pre], P)
            assert (ref_post == tgt).mean() > 0.999
            label_mean = float(lbits[w_.dev_of[tgt]].mean())
            for enc in ["float64", "float32"] + [f"fixed-{b}" for b in FIXED_BITS]:
                Q = quantize(P, enc)
                paths, hops, post = deliver(w_, w_.dev_of[pre], Q)
                ok = post == tgt
                dev_ok = w_.dev_of[post] == w_.dev_of[tgt]
                abits = {"float64": 192, "float32": 96}.get(enc) or 3 * int(enc.split("-")[1])
                mc_bits, aer_bits, tx = bit_hops(paths, hops, pre, N, abits)
                # where do failures sit? radius of the target device
                r_t = 2 * np.arctanh(np.linalg.norm(w_.net.X[w_.dev_of[tgt]], axis=1))
                row = {
                    "graph": gname,
                    "wiring": wname,
                    "encoding": enc,
                    "addr_bits": abits,
                    "neuron_correct": float(ok.mean()),
                    "device_correct": float(dev_ok.mean()),
                    "fail_min_target_radius": float(r_t[~ok].min()) if (~ok).any() else np.nan,
                    "tx_per_spike": tx,
                    "bit_hops_per_spike": mc_bits,
                    "aer_bit_hops_per_spike": aer_bits,
                    "overhead_vs_aer": mc_bits / aer_bits,
                    "path_label_bits_mean": label_mean,
                }
                rows.append(row)
                print(
                    f"  {wname:6s} {enc:9s} {abits:3d} bits/target: neuron ok "
                    f"{row['neuron_correct']:.5f} (device {row['device_correct']:.5f}, "
                    f"fails from r {row['fail_min_target_radius']:.1f}) | "
                    f"{mc_bits / 8 / 1024:.1f} KiB-hops/spike vs AER "
                    f"{aer_bits / 8 / 1024:.2f} -> x{row['overhead_vs_aer']:.1f}"
                )
            # hypothetical path labels: same tree, address = label bits per target
            mc_lab, aer_lab, _ = bit_hops(ref_paths, ref_hops, pre, N, label_mean)
            print(
                f"  {wname:6s} path-label ~{label_mean:.0f} bits/target (not implemented): "
                f"x{mc_lab / aer_lab:.1f} vs AER"
            )
            rows.append(
                {
                    "graph": gname,
                    "wiring": wname,
                    "encoding": "path-label (hypothetical)",
                    "addr_bits": label_mean,
                    "bit_hops_per_spike": mc_lab,
                    "aer_bit_hops_per_spike": aer_lab,
                    "overhead_vs_aer": mc_lab / aer_lab,
                    "path_label_bits_mean": label_mean,
                }
            )
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "phase7h_packet_size.csv", index=False)


if __name__ == "__main__":
    main()
