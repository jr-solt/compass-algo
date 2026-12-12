"""Phase 7e: 7c/7d learning with every spike actually routed - latency and packets.

7c/7d looked up each synapse's receiver directly (legitimate: 7b proved greedy to a
point lands on its Voronoi device). Here every synapse carries its real greedy path
from the sender's device to its target point, so:

  * latency: a spike fired at tick t reaches its receiver at t + hops (1 tick/hop);
  * coincidence needs the spike to arrive inside the presentation window: cued
    neurons fire at a random tick in [0, Wn/2), and a pre->post pair counts as
    co-firing only if post fired *and* the spike arrived before tick Wn. Late
    arrivals are treated like "post silent" (depressed), as timing-based learning
    would;
  * packets: each spike goes out as table-free geometric multicast (7a): one packet
    per distinct path prefix, i.e. it splits where its targets' next hops diverge.
    Multicast cost is a snapshot at each eval (every 5k steps); unicast hop totals
    are exact over the whole run.

Windows Wn in {inf (= 7c timing), 32, 16, 8} ticks, against mesh1k hop counts
(mean ~16 for random wiring, p99 ~30). Rules: copy (7c winner) and random turnover.
Task, substrate and learning parameters as 7c/7d; 30k steps; 1 seed (7c/7d sd <=
0.01).

Extra metrics: AUC on *timely* synapses only (hops < Wn/2, i.e. would usually arrive
in time), mean hops per synapse and per mate synapse, transmissions per spike, and
the hottest device's share of forwarding load.

Run: uv run python experiments/phase7e_routed_learning.py TASK [WINDOWS...]
     uv run python experiments/phase7e_routed_learning.py merge
Results: results/phase7e_routed_learning.csv
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import phase7c_point_learning as p7c  # sibling experiment module
from scipy.stats import rankdata

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
STEPS = 30_000
EVAL_EVERY = 5_000
LMAX = 96
K = p7c.K
HASH_MUL = np.int64(1_000_003)


def route(w_: p7c.World, src_dev: np.ndarray, P: np.ndarray):
    """Strict greedy from each source device toward its point, all at once.
    Returns (paths (B, LMAX) padded with -1, hops (B,))."""
    X, den, nb = w_.net.X, w_.net.den, w_.net.nb
    B = len(src_dev)
    paths = np.full((B, LMAX), -1, dtype=np.int32)
    cur = src_dev.astype(np.int64).copy()
    paths[:, 0] = cur
    hops = np.zeros(B, dtype=np.int32)
    live = np.ones(B, bool)
    for h in range(1, LMAX):
        idx = np.flatnonzero(live)
        if idx.size == 0:
            break
        c = cur[idx]
        y = P[idx]
        own = ((X[c] - y) ** 2).sum(1) / den[c]
        cand = nb[c]  # (b, maxdeg) padded with self
        ck = ((X[cand] - y[:, None, :]) ** 2).sum(-1) / den[cand]
        j = ck.argmin(1)
        best = cand[np.arange(idx.size), j]
        move = ck[np.arange(idx.size), j] < own
        stop = idx[~move]
        live[stop] = False
        go = idx[move]
        cur[go] = best[move]
        paths[go, h] = best[move]
        hops[go] = h
    assert not live.any(), "path longer than LMAX"
    return paths, hops


def multicast(paths: np.ndarray, hops: np.ndarray, owner: np.ndarray, n_neurons: int, n_dev: int):
    """Table-free multicast cost of every neuron's spike.

    One transmission per distinct path prefix (packets split where next hops
    diverge, never re-merge). Returns (tx per neuron, forwarding load per device
    summed over neurons = load if every neuron fires once)."""
    tx = np.zeros(n_neurons)
    load = np.zeros(n_dev)
    h = owner.astype(np.int64) * HASH_MUL + paths[:, 0]
    for lvl in range(hops.max()):
        sel = hops > lvl
        if not sel.any():
            break
        nxt = paths[sel, lvl + 1].astype(np.int64)
        hl = h[sel] * HASH_MUL + nxt  # prefix up to the node *receiving* at lvl+1
        _, first = np.unique(hl, return_index=True)
        senders = paths[sel, lvl][first]
        np.add.at(tx, owner[sel][first], 1)
        np.add.at(load, senders, 1)
        h[sel] = hl
    return tx, load


def auc(pre, post, Wt, use, groups, member, n, rng):
    aucs = []
    for g in rng.choice(len(groups), min(50, len(groups)), replace=False):
        grp = groups[g]
        cue = rng.choice(grp, max(1, int(p7c.TEST_CUE * len(grp))), replace=False)
        in_cue = np.zeros(n, bool)
        in_cue[cue] = True
        sel = in_cue[pre] & use
        drive = np.bincount(post[sel], weights=Wt[sel], minlength=n)
        cand = ~in_cue
        lab = member[cand] == g
        if lab.sum() == 0:
            continue
        r = rankdata(drive[cand])
        n1, n0 = lab.sum(), (~lab).sum()
        aucs.append((r[lab].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    return float(np.mean(aucs))


def run(w_: p7c.World, kind: str, cond: str, window: float, seed: int, rows: list):
    rng = np.random.default_rng(seed)
    groups = w_.groups[kind]
    member = np.empty(w_.N, dtype=np.int64)
    for g, grp in enumerate(groups):
        member[grp] = g
    N = w_.N
    pre = np.repeat(np.arange(N), K)
    tgt = rng.integers(0, N - 1, size=N * K)
    tgt += tgt >= pre
    P = w_.NP[tgt].copy()
    post = w_.receivers(P)
    paths, hops = route(w_, w_.dev_of[pre], P)
    land = paths[np.arange(len(pre)), hops]
    assert (land == w_.dev_of[post]).all(), "greedy landing != Voronoi device"
    Wt = np.full(len(pre), p7c.W0)
    src_buf = np.full((N, p7c.BUF), -1)
    src_ptr = np.zeros(N, dtype=np.int64)
    fire_t = np.zeros(N)
    finite = np.isfinite(window)
    half = int(window // 2) if finite else 1
    moves = uni_total = spikes = late = coinc_pairs = 0
    t0 = time.perf_counter()
    for step in range(1, STEPS + 1):
        grp = groups[int(rng.integers(len(groups)))]
        active = np.zeros(N, bool)
        active[rng.choice(grp, max(1, int(p7c.CUE_FRAC * len(grp))), replace=False)] = True
        active[rng.random(N) < p7c.NOISE_FRAC] = True
        act_idx = np.flatnonzero(active)
        fire_t[act_idx] = rng.integers(0, half, act_idx.size) if finite else 0
        s = (act_idx[:, None] * K + np.arange(K)[None]).ravel()
        post_on = active[post[s]]
        if finite:
            arrive = fire_t[pre[s]] + hops[s]
            on_time = arrive < window
            late += int((post_on & ~on_time).sum())
            both = post_on & on_time
        else:
            both = post_on
        coinc_pairs += int(post_on.sum())
        Wt[s] = np.clip(Wt[s] + np.where(both, p7c.ETA, -p7c.ETA / 4), 0.0, 1.0)
        spikes += act_idx.size
        uni_total += int(hops[s].sum())
        hit = s[both]
        if hit.size:
            order = hit[rng.permutation(hit.size)]
            _, first = np.unique(post[order], return_index=True)
            rec, src_ = post[order[first]], pre[order[first]]
            src_buf[rec, src_ptr[rec] % p7c.BUF] = src_
            src_ptr[rec] += 1
        if step % p7c.T_MOVE == 0:
            weak = np.flatnonzero(Wt < p7c.PRUNE)
            if weak.size:
                moves += weak.size
                owner = pre[weak]
                if cond == "random":
                    P[weak] = w_.NP[rng.integers(0, N, weak.size)]
                else:  # copy, fall back to random when no usable source
                    src = src_buf[owner, rng.integers(0, p7c.BUF, weak.size)]
                    cur = post.reshape(-1, K)[owner]
                    src[(cur == src[:, None]).any(1) | (src == owner)] = -1
                    rnd = rng.integers(0, N, weak.size)
                    P[weak] = w_.NP[np.where(src >= 0, src, rnd)]
                post[weak] = w_.receivers(P[weak])
                ws = weak[post[weak] == pre[weak]]
                if ws.size:
                    P[ws] = w_.NP[rng.integers(0, N, ws.size)]
                    post[ws] = w_.receivers(P[ws])
                paths[weak], hops[weak] = route(w_, w_.dev_of[pre[weak]], P[weak])
                Wt[weak] = p7c.W0
        if step % EVAL_EVERY == 0:
            tx_n, load = multicast(paths, hops, pre, N, w_.n_dev)
            mates = member[pre] == member[post]
            timely = hops < (window / 2 if finite else np.inf)
            rows.append(
                {
                    "task": kind,
                    "condition": cond,
                    "window": window,
                    "step": step,
                    "mate_frac": float(mates.mean()),
                    "auc": auc(pre, post, Wt, np.ones(len(pre), bool), groups, member, N, rng),
                    "auc_timely": auc(pre, post, Wt, timely, groups, member, N, rng),
                    "hops_mean": float(hops.mean()),
                    "hops_mate_mean": float(hops[mates].mean()) if mates.any() else np.nan,
                    "tx_per_spike_now": float(tx_n.mean()),
                    "unicast_per_spike_run": uni_total / spikes,
                    "late_frac_of_cofiring": late / max(coinc_pairs, 1),
                    "hot_device_share": float(load.max() / load.sum()),
                    "hot_over_mean": float(load.max() / load.mean()),
                    "moves_per_synapse": moves / len(pre),
                }
            )
    r = rows[-1]
    print(
        f"{kind:7s} {cond:6s} W={window:>4}: mates {r['mate_frac']:.3f} AUC {r['auc']:.3f} "
        f"(timely {r['auc_timely']:.3f}) hops {r['hops_mean']:.1f} (mates "
        f"{r['hops_mate_mean']:.1f}) tx/spike {r['tx_per_spike_now']:.0f} late "
        f"{r['late_frac_of_cofiring']:.0%} | {time.perf_counter() - t0:.0f}s",
        flush=True,
    )


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    if sys.argv[1] == "merge":
        df = pd.concat(pd.read_csv(f) for f in sorted(RESULTS_DIR.glob("phase7e_*_W*.csv")))
        df.to_csv(RESULTS_DIR / "phase7e_routed_learning.csv", index=False)
        cols = ["mate_frac", "auc", "auc_timely", "hops_mean", "hops_mate_mean"]
        cols += ["tx_per_spike_now", "late_frac_of_cofiring", "hot_over_mean"]
        final = df[df.step == STEPS].set_index(["task", "condition", "window"])[cols]
        print(final.round(3).to_string())
        return
    kind = sys.argv[1]
    windows = [float(a) for a in sys.argv[2:]] or [np.inf, 32.0, 16.0, 8.0]
    w_ = p7c.World(p7c.SEED + 1)
    w_.groups = {"random": w_.assemblies("random"), "spatial": w_.assemblies("spatial")}
    for window in windows:
        rows: list = []
        for cond in ("copy", "random"):
            run(w_, kind, cond, window, p7c.SEED + 100, rows)
        tag = "inf" if not np.isfinite(window) else int(window)
        pd.DataFrame(rows).to_csv(RESULTS_DIR / f"phase7e_{kind}_W{tag}.csv", index=False)


if __name__ == "__main__":
    main()
