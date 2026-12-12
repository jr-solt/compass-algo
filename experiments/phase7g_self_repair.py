"""Phase 7g: self-repair - devices fail, nothing is re-embedded, does it heal?

Hypothesis (from 7a-7f): when a device dies, survivors keep their coordinates and
keep forwarding greedily. A spike aimed at a dead device's point still stops
*somewhere* - greedy always ends at a local minimum - ideally at the live device
that now owns that region (its Voronoi cell is absorbed by its neighbours). Wrong
or useless deliveries are just rewiring noise, which the copy rule (7c) already
cleans up. No routing tables to rebuild, no re-embedding.

Part A - routing only. Kill devices (no learning); for every synapse of a live
sender (random wiring, K = 20), compare greedy's landing device with the true nearest
*live* device to the target point (the absorbed-Voronoi owner):
  correct   - landed on the absorbed-Voronoi owner
  wrong     - stopped at another live device (local minimum created by the hole)
  cut       - owner is in another connected component (no physical path exists)
Failure modes: random f in {5, 10, 20, 30, 50%}; region (a physically contiguous
patch, f in {5, 10, 20%}); root (the devices nearest the tree root, 5%, 10%).

Part B - learning. Spatial assemblies, copy rule, 7e timing (window 16 ticks,
routed spikes). Train 30k steps, kill devices, run 20k more under:
  copy     - learning and rewiring continue (self-repair)
  frozen   - weights and wiring frozen at failure time
  oracle   - copy, but every spike delivered to the absorbed-Voronoi owner, i.e. a
             system that instantly re-routes perfectly (upper bound for repair)
  none     - control: same continuation with no failure (continued training alone)
AUC is over assemblies that keep >= half their members, cueing live members only.

Run: uv run python experiments/phase7g_self_repair.py routing
     uv run python experiments/phase7g_self_repair.py learn MODE FRAC   (e.g. random 0.1)
     uv run python experiments/phase7g_self_repair.py merge
Results: results/phase7g_routing.csv, results/phase7g_learning.csv
"""

from __future__ import annotations

import copy
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import phase7c_point_learning as p7c  # sibling experiment modules
from scipy.sparse.csgraph import connected_components
from scipy.stats import rankdata

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
SEED = 42
K = p7c.K
LMAX = 128
WINDOW = 16
PRE_STEPS, POST_STEPS, EVAL_EVERY = 30_000, 20_000, 2_500


# --------------------------------------------------------------- failure sets


def kill_set(w_: p7c.World, mode: str, frac: float, rng) -> np.ndarray:
    n = w_.n_dev
    k = int(round(frac * n))
    if mode == "random":
        return rng.choice(n, k, replace=False)
    if mode == "region":  # physical patch around a random device
        c = w_.pos2d[int(rng.integers(n))]
        return np.argsort(((w_.pos2d - c) ** 2).sum(1))[:k]
    if mode == "root":  # the devices hop-nearest the tree root (radius ~0)
        root = int(np.argmin((w_.net.X**2).sum(1)))
        return np.argsort(w_.net.hops[root] + rng.random(n) * 0.1)[:k]
    raise ValueError(mode)


class Live:
    """Routing state over surviving devices (coordinates unchanged)."""

    def __init__(self, w_: p7c.World, dead: np.ndarray):
        n = w_.n_dev
        self.alive = np.ones(n, bool)
        self.alive[dead] = False
        nb = w_.net.nb.copy()
        self_idx = np.repeat(np.arange(n)[:, None], nb.shape[1], 1)
        nb[~self.alive[nb]] = self_idx[~self.alive[nb]]  # dead neighbours: never chosen
        self.nb = nb
        a = (w_.net.hops == 1) & self.alive[:, None] & self.alive[None, :]
        _, self.comp = connected_components(a.astype(np.int8), directed=False)
        self.live_idx = np.flatnonzero(self.alive)

    def route(self, w_: p7c.World, src_dev: np.ndarray, P: np.ndarray):
        X, den = w_.net.X, w_.net.den
        cur = src_dev.astype(np.int64).copy()
        hops = np.zeros(len(cur), dtype=np.int32)
        live = np.ones(len(cur), bool)
        for h in range(1, LMAX):
            idx = np.flatnonzero(live)
            if idx.size == 0:
                break
            c, y = cur[idx], P[idx]
            own = ((X[c] - y) ** 2).sum(1) / den[c]
            cand = self.nb[c]
            ck = ((X[cand] - y[:, None, :]) ** 2).sum(-1) / den[cand]
            j = ck.argmin(1)
            best = cand[np.arange(idx.size), j]
            move = ck[np.arange(idx.size), j] < own
            live[idx[~move]] = False
            go = idx[move]
            cur[go] = best[move]
            hops[go] = h
        assert not live.any()
        return cur, hops

    def owner(self, w_: p7c.World, P: np.ndarray) -> np.ndarray:
        """Nearest live device to each point (the absorbed Voronoi cell's owner)."""
        X, den = w_.net.X[self.live_idx], w_.net.den[self.live_idx]
        out = np.empty(len(P), dtype=np.int64)
        for i in range(0, len(P), 2_000):
            p = P[i : i + 2_000]
            out[i : i + 2_000] = self.live_idx[
                (((p[:, None, :] - X[None]) ** 2).sum(-1) / den[None]).argmin(1)
            ]
        return out


def local_neuron(w_: p7c.World, dev: np.ndarray, P: np.ndarray) -> np.ndarray:
    cand = dev[:, None] * p7c.PER_DEV + np.arange(p7c.PER_DEV)[None]
    nk = ((P[:, None, :] - w_.NP[cand]) ** 2).sum(-1) / w_.np_den[cand]
    return cand[np.arange(len(dev)), nk.argmin(1)]


# ------------------------------------------------------------------ part A


def routing_part(w_: p7c.World) -> None:
    rng = np.random.default_rng(SEED)
    N = w_.N
    pre = np.repeat(np.arange(N), K)
    tgt = rng.integers(0, N - 1, size=N * K)
    tgt += tgt >= pre
    P = w_.NP[tgt]
    rows = []
    cases = [("random", f) for f in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5)]
    cases += [("region", f) for f in (0.05, 0.1, 0.2)] + [("root", f) for f in (0.05, 0.1)]
    for mode, frac in cases:
        for rep in range(3 if frac > 0 else 1):
            dead = kill_set(w_, mode, frac, np.random.default_rng(SEED + rep)) if frac else []
            lv = Live(w_, np.asarray(dead, dtype=np.int64))
            sel = lv.alive[w_.dev_of[pre]]
            sdev = w_.dev_of[pre[sel]]
            land, hops = lv.route(w_, sdev, P[sel])
            own = lv.owner(w_, P[sel])
            was_dead = ~lv.alive[w_.dev_of[tgt[sel]]]
            cut = lv.comp[own] != lv.comp[sdev]
            correct = land == own
            rows.append(
                {
                    "mode": mode,
                    "frac": frac,
                    "rep": rep,
                    "synapses": int(sel.sum()),
                    "target_dead": float(was_dead.mean()),
                    "correct": float(correct.mean()),
                    "wrong": float((~correct & ~cut).mean()),
                    "cut": float(cut.mean()),
                    "correct_if_target_alive": float(correct[~was_dead].mean()),
                    "correct_if_target_dead": float(correct[was_dead].mean())
                    if was_dead.any()
                    else np.nan,
                    "hops_mean": float(hops.mean()),
                }
            )
            r = rows[-1]
            print(
                f"{mode:6s} {frac:4.0%} rep {rep}: correct {r['correct']:.4f} wrong "
                f"{r['wrong']:.4f} cut {r['cut']:.4f} | target dead {r['target_dead']:.3f} "
                f"(correct {r['correct_if_target_dead']:.3f}) hops {r['hops_mean']:.1f}",
                flush=True,
            )
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "phase7g_routing.csv", index=False)


# ------------------------------------------------------------------ part B


class Sim:
    def __init__(self, w_: p7c.World, groups: list[np.ndarray], seed: int):
        self.w, self.rng = w_, np.random.default_rng(seed)
        N = w_.N
        self.groups_all = groups
        self.member = np.empty(N, dtype=np.int64)
        for g, grp in enumerate(groups):
            self.member[grp] = g
        self.pre = np.repeat(np.arange(N), K)
        tgt = self.rng.integers(0, N - 1, size=N * K)
        tgt += tgt >= self.pre
        self.P = w_.NP[tgt].copy()
        self.live = Live(w_, np.array([], dtype=np.int64))
        self.neuron_alive = np.ones(N, bool)
        self.syn_alive = np.ones(len(self.pre), bool)
        self.oracle = False
        self.frozen = False
        self._deliver(np.arange(len(self.pre)))
        self.W = np.full(len(self.pre), p7c.W0)
        self.src_buf = np.full((N, p7c.BUF), -1)
        self.src_ptr = np.zeros(N, dtype=np.int64)
        self.fire_t = np.zeros(N)
        self._groups_live()

    def _deliver(self, idx: np.ndarray) -> None:
        w_ = self.w
        if not hasattr(self, "post"):
            self.post = np.zeros(len(self.pre), dtype=np.int64)
            self.hops = np.zeros(len(self.pre), dtype=np.int32)
        if idx.size == 0:
            return
        land, hops = self.live.route(w_, w_.dev_of[self.pre[idx]], self.P[idx])
        if self.oracle:
            land = self.live.owner(w_, self.P[idx])  # perfect instant re-routing
        self.post[idx] = local_neuron(w_, land, self.P[idx])
        self.hops[idx] = hops

    def _groups_live(self) -> None:
        self.groups = []
        self.gid = []
        for g, grp in enumerate(self.groups_all):
            a = grp[self.neuron_alive[grp]]
            if a.size >= max(5, len(grp) // 2):
                self.groups.append(a)
                self.gid.append(g)

    def fail(self, dead: np.ndarray, oracle: bool, frozen: bool) -> dict:
        w_ = self.w
        self.live = Live(w_, dead)
        self.neuron_alive = self.live.alive[w_.dev_of]
        self.syn_alive = self.neuron_alive[self.pre]
        self.oracle, self.frozen = oracle, frozen
        old_post = self.post.copy()
        self.hops_before = self.hops.copy()
        self._deliver(np.flatnonzero(self.syn_alive))
        self._groups_live()
        lost = self.syn_alive & ~self.neuron_alive[old_post]
        changed = self.syn_alive & (self.post != old_post)
        # learned synapses (mate, live target) that now land somewhere else
        mate = self.syn_alive & ~lost & (self.member[self.pre] == self.member[old_post])
        other = self.syn_alive & ~lost & ~mate
        return {
            "syn_lost_target": float(lost[self.syn_alive].mean()),
            "syn_redelivered": float(changed[self.syn_alive].mean()),
            "mate_syn_misdelivered": float(changed[mate].mean()) if mate.any() else 0.0,
            "other_live_syn_misdelivered": float(changed[other].mean()),
            "mate_syn_hops_before": float(self.hops_before[mate].mean()),
        }

    def step(self) -> None:
        rng, N = self.rng, self.w.N
        grp = self.groups[int(rng.integers(len(self.groups)))]
        active = np.zeros(N, bool)
        active[rng.choice(grp, max(1, int(p7c.CUE_FRAC * len(grp))), replace=False)] = True
        active[(rng.random(N) < p7c.NOISE_FRAC) & self.neuron_alive] = True
        act = np.flatnonzero(active)
        self.fire_t[act] = rng.integers(0, WINDOW // 2, act.size)
        if self.frozen:
            return
        s = (act[:, None] * K + np.arange(K)[None]).ravel()
        on = active[self.post[s]] & (self.fire_t[self.pre[s]] + self.hops[s] < WINDOW)
        self.W[s] = np.clip(self.W[s] + np.where(on, p7c.ETA, -p7c.ETA / 4), 0.0, 1.0)
        hit = s[on]
        if hit.size:
            order = hit[rng.permutation(hit.size)]
            _, first = np.unique(self.post[order], return_index=True)
            rec, src = self.post[order[first]], self.pre[order[first]]
            self.src_buf[rec, self.src_ptr[rec] % p7c.BUF] = src
            self.src_ptr[rec] += 1

    def move(self) -> None:
        if self.frozen:
            return
        w_, rng = self.w, self.rng
        weak = np.flatnonzero((self.W < p7c.PRUNE) & self.syn_alive)
        if weak.size == 0:
            return
        owner = self.pre[weak]
        src = self.src_buf[owner, rng.integers(0, p7c.BUF, weak.size)]
        cur = self.post.reshape(-1, K)[owner]
        src[(cur == src[:, None]).any(1) | (src == owner)] = -1
        src[(src >= 0) & ~self.neuron_alive[np.maximum(src, 0)]] = -1
        live_neurons = np.flatnonzero(self.neuron_alive)
        rnd = live_neurons[rng.integers(0, live_neurons.size, weak.size)]
        self.P[weak] = w_.NP[np.where(src >= 0, src, rnd)]
        self._deliver(weak)
        self.W[weak] = p7c.W0

    def evaluate(self) -> dict:
        # fixed cues over *all* surviving groups: a 50-group random sample moved
        # AUC by ~0.03 between evaluations of the same state
        rng, N = np.random.default_rng(999), self.w.N
        use = self.syn_alive & (self.hops < WINDOW // 2)  # timely synapses (7e)
        aucs = []
        for i in range(len(self.groups)):
            grp, g = self.groups[i], self.gid[i]
            cue = rng.choice(grp, max(1, int(p7c.TEST_CUE * len(grp))), replace=False)
            in_cue = np.zeros(N, bool)
            in_cue[cue] = True
            sel = in_cue[self.pre] & use
            drive = np.bincount(self.post[sel], weights=self.W[sel], minlength=N)
            cand = ~in_cue & self.neuron_alive
            lab = self.member[cand] == g
            if lab.sum() == 0:
                continue
            r = rankdata(drive[cand])
            n1, n0 = lab.sum(), (~lab).sum()
            aucs.append((r[lab].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
        sa = self.syn_alive
        mates = (self.member[self.pre] == self.member[self.post]) & sa
        return {
            "auc": float(np.mean(aucs)),
            "mate_frac": float(mates.sum() / sa.sum()),
            "hops_mean": float(self.hops[sa].mean()),
            "groups_alive": len(self.groups),
        }


def learning_part(w_: p7c.World, mode: str, frac: float) -> None:
    groups = w_.groups["spatial"]
    rows = []
    t0 = time.perf_counter()
    base = Sim(w_, groups, SEED + 7)
    for step in range(1, PRE_STEPS + 1):
        base.step()
        if step % p7c.T_MOVE == 0:
            base.move()
    pre_eval = base.evaluate()
    print(
        f"pre-trained {PRE_STEPS} steps: {pre_eval} ({time.perf_counter() - t0:.0f}s)", flush=True
    )
    dead = kill_set(w_, mode, frac, np.random.default_rng(SEED))
    for cond in ("none", "copy", "frozen", "oracle"):
        base.w = None  # don't deep-copy the shared world
        sim = copy.deepcopy(base)
        base.w = sim.w = w_
        sim.rng = np.random.default_rng(SEED + 11)
        kill = dead if cond != "none" else np.array([], dtype=np.int64)  # no-failure control
        info = sim.fail(kill, oracle=cond == "oracle", frozen=cond == "frozen")
        e0 = sim.evaluate()
        rows.append({"mode": mode, "frac": frac, "condition": cond, "step": 0, **info, **e0})
        rows.append(
            {"mode": mode, "frac": frac, "condition": cond, "step": -1, **pre_eval}
        )  # step -1 = just before failure
        for step in range(1, POST_STEPS + 1):
            sim.step()
            if step % p7c.T_MOVE == 0:
                sim.move()
            if step % EVAL_EVERY == 0:
                rows.append(
                    {"mode": mode, "frac": frac, "condition": cond, "step": step, **sim.evaluate()}
                )
        r = rows[-1]
        print(
            f"{mode} {frac:.0%} {cond:6s}: before {pre_eval['auc']:.3f} -> just after "
            f"{e0['auc']:.3f} -> +{POST_STEPS} {r['auc']:.3f} | lost-target syn "
            f"{info['syn_lost_target']:.3f}, redelivered {info['syn_redelivered']:.3f} "
            f"(learned {info['mate_syn_misdelivered']:.3f}, other live "
            f"{info['other_live_syn_misdelivered']:.3f}), "
            f"groups {e0['groups_alive']} | {time.perf_counter() - t0:.0f}s",
            flush=True,
        )
    pd.DataFrame(rows).to_csv(
        RESULTS_DIR / f"phase7g_learn_{mode}_{int(frac * 100)}.csv", index=False
    )


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    if sys.argv[1] == "merge":
        df = pd.concat(pd.read_csv(f) for f in sorted(RESULTS_DIR.glob("phase7g_learn_*.csv")))
        df.to_csv(RESULTS_DIR / "phase7g_learning.csv", index=False)
        piv = df.pivot_table(index=["mode", "frac", "condition"], columns="step", values="auc")
        print(piv.round(3).to_string())
        return
    w_ = p7c.World(p7c.SEED + 1)
    w_.assemblies("random")  # consume the rng exactly as 7e did, so groups match 7e
    w_.groups = {"spatial": w_.assemblies("spatial")}
    if sys.argv[1] == "routing":
        routing_part(w_)
    else:
        learning_part(w_, sys.argv[2], float(sys.argv[3]))


if __name__ == "__main__":
    main()
