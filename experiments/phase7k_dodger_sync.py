"""Phase 7k: sync Dodger's shared dictionaries every N frames instead of every frame.

7j: on a 196-device eye, ~98% of the traffic is keeping the shared dictionaries
(patch types T, object prototypes O, shift kernels K) identical on every device,
because every position adapts them every frame. Here all devices match against the
*published* dictionaries, and their adaptations are buffered and merged into the
published copy only every N frames:
  * each frame: match against the published copy; each matched patch (or object
    window, or shift co-firing estimate) is added to per-type sums and counts (new
    types are still published at once - a rare, one-row broadcast);
  * every N frames: merge (see SyncAgent: move toward the mean by
    1 - (1 - lr)^count, optionally sending the mean 8-bit quantized), clear sums.
With this rule N = 1 is not the original (a type matched c times in one frame moves
1 - (1 - lr)^c, not lr * c), so it gets its own control; the original's own runs
(per-frame sum, i.e. Dodger as published) are the second reference. Learning from scratch, 100k
steps (Dodger's protocol), score = food caught - foe hit rate over 80k-100k.

Traffic: the sync all-reduce per window of N frames carries, on every tree edge, the
union of types adapted in that subtree (up) and the merged set (down); per frame it
is that divided by N. Measured from 3,000 logged frames of a trained agent.

Run: uv run python experiments/phase7k_dodger_sync.py run SEED N [q8] [rREFRESH]
     uv run python experiments/phase7k_dodger_sync.py cost
     uv run python experiments/phase7k_dodger_sync.py merge
Results: results/phase7k_sync.csv, results/phase7k_cost.csv
"""

from __future__ import annotations

import pickle
import sys
import time

import numpy as np
import pandas as pd
import phase7j_dodger_distributed as p7j  # sibling experiment module

BallWorld = p7j.BallWorld  # dodger's world, via the path 7j sets up

RESULTS_DIR = p7j.RESULTS_DIR
STEPS, WINDOW = 100_000, 5_000


def quantize8(d: np.ndarray) -> np.ndarray:
    """Per-row symmetric 8-bit quantization (rows along the last axis)."""
    flat = d.reshape(-1, d.shape[-1])
    s = np.abs(flat).max(1, keepdims=True) / 127.0
    s[s == 0] = 1.0
    return (np.round(flat / s) * s).reshape(d.shape)


class _Recorder(np.ndarray):
    """ndarray that logs np.add.at(self, idx, vals) calls (the prototype updates)."""

    def __array_ufunc__(self, ufunc, method, *inputs, **kw):
        if method == "at" and ufunc is np.add and inputs[0] is self:
            self.log.append((np.asarray(inputs[1]).copy(), np.asarray(inputs[2]).copy()))
        args = [x.view(np.ndarray) if isinstance(x, _Recorder) else x for x in inputs]
        if "out" in kw:
            kw["out"] = tuple(
                o.view(np.ndarray) if isinstance(o, _Recorder) else o for o in kw["out"]
            )
        return getattr(ufunc, method)(*args, **kw)


def _recorder(a: np.ndarray) -> _Recorder:
    r = a.view(_Recorder)
    r.log = []
    return r


class SyncAgent(p7j.DistObjectAgent):
    """Devices match against published dictionaries; updates merge every N frames.

    Merge rule (decentralisable - only sums travel): over the window each device
    contributes, per type, the sum of the vectors it matched and their count; the
    merged prototype moves toward the mean by 1 - (1 - lr)^count (each match one EMA
    step), then is renormalised. Shift kernels likewise per (move, type), with the
    co-firing estimate ov in place of a matched vector. Summing per-frame deltas
    instead overshoots (a type matched in 30 places moves 0.6 per frame, 6.0 over
    10 frames) and destroyed learning in a first attempt."""

    sync_every = 1
    quant = False

    def _bufs(self):
        if not hasattr(self, "sT"):
            self.sT, self.cT = np.zeros_like(self.T), np.zeros(len(self.T))
            self.sO, self.cO = np.zeros_like(self.O), np.zeros(len(self.O))
            self.sK, self.cK = np.zeros_like(self.K), np.zeros(self.K.shape[:2])

    def _capture(self, name, lr, sums, counts, run):
        M0 = getattr(self, name)
        n0 = self.n_types if name == "T" else self.n_obj
        pub = M0.copy()
        rec = _recorder(M0)
        setattr(self, name, rec)
        try:
            out = run()
        finally:
            setattr(self, name, M0)
        for idx, vals in rec.log:  # vals = lr * (X - published row)
            X = vals / lr + pub[idx]
            old = idx < n0  # rows born this frame stay published
            np.add.at(sums, idx[old], X[old])
            np.add.at(counts, idx[old], 1.0)
        M0[:n0] = pub[:n0]  # devices keep the published copy
        return out

    def see(self, frame, grow=True):
        self._bufs()
        return self._capture(
            "T", self.patch_lr, self.sT, self.cT, lambda: p7j.DistObjectAgent.see(self, frame, grow)
        )

    def feature_map(self, frame):
        self._bufs()
        return self._capture(
            "O", self.obj_lr, self.sO, self.cO, lambda: p7j.DistObjectAgent.feature_map(self, frame)
        )

    def _learn_shift(self, B):
        self._bufs()
        a = self.prev_action
        if a is None or self.B_prev is None:
            return super()._learn_shift(B)
        n = self.n_feat_types()
        idx = np.flatnonzero(self.B_prev[:n].any(axis=(1, 2)))
        K0 = self.K[a].copy()
        super()._learn_shift(B)
        if idx.size:
            ov = (self.K[a][idx] - K0[idx]) / self.shift_lr + K0[idx]
            self.sK[a, idx] += ov
            self.cK[a, idx] += 1.0
        self.K[a] = K0

    def _merge(self, M, sums, counts, lr, norm):
        rows = np.flatnonzero(counts.reshape(-1) > 0)
        if rows.size == 0:
            return
        Mf, Sf, Cf = M.reshape(-1, M.shape[-1]), sums.reshape(-1, M.shape[-1]), counts.reshape(-1)
        target = Sf[rows] / Cf[rows, None]
        if self.quant:  # 8-bit what travels: the mean target
            target = quantize8(target)
        step = 1.0 - (1.0 - lr) ** Cf[rows]
        Mf[rows] += step[:, None] * (target - Mf[rows])
        if norm:
            Mf[rows] /= np.linalg.norm(Mf[rows], axis=1, keepdims=True)
        Sf[rows] = 0.0
        Cf[rows] = 0.0

    def act(self, frame, reward, body=None):
        action = super().act(frame, reward, body)
        if self.t % self.sync_every == 0:
            self._merge(self.T, self.sT, self.cT, self.patch_lr, True)
            self._merge(self.O, self.sO, self.cO, self.obj_lr, True)
            self._merge(self.K, self.sK, self.cK, self.shift_lr, False)
        return action


def run(seed: int, n_sync: int, quant: bool, refresh: int = 100) -> None:
    agent = SyncAgent(
        reflex=0.0, learn=True, pretrain=20_000, seed=seed, refresh=refresh, **p7j.AGENT_KW
    )
    agent.sync_every, agent.quant = n_sync, quant
    world = BallWorld(seed=seed, food_frac=0.5)
    frame, reward = world.reset(), 0.0
    tag = f"N{n_sync}{'q8' if quant else ''}{f'r{refresh}' if refresh != 100 else ''}"
    rows, hits, arrived, eaten, food = [], 0, 0, 0, 0
    t0 = time.perf_counter()
    for t in range(1, STEPS + 1):
        a = agent.act(frame, reward)
        frame, reward, info = world.step(a)
        hits, arrived = hits + info["hits"], arrived + info["arrived"]
        eaten, food = eaten + info["eaten"], food + info["food_arrived"]
        if t % WINDOW == 0:
            hr, fr = hits / max(arrived, 1), eaten / max(food, 1)
            rows.append(
                {
                    "seed": seed,
                    "sync": tag,
                    "step": t,
                    "hit": hr,
                    "food": fr,
                    "score": fr - hr,
                    "patch_types": agent.n_types,
                    "object_types": agent.n_obj,
                }
            )
            print(
                f"  [{tag} s{seed}] step {t:>6}  hit {hr:5.1%}  food {fr:5.1%}  "
                f"score {fr - hr:+.3f}  ({time.perf_counter() - t0:.0f}s)",
                flush=True,
            )
            hits = arrived = eaten = food = 0
    pd.DataFrame(rows).to_csv(RESULTS_DIR / f"phase7k_{tag}_s{seed}.csv", index=False)


def cost(frames: int = 3_000) -> None:
    """Sync bits per frame for each N, from a trained agent's per-device updates."""
    g, _ = p7j.eye_graph()
    sheet = p7j.Sheet(g)
    n = p7j.G * p7j.G
    depth = sheet.depth()
    order = sorted(range(n), key=lambda v: -depth[v])
    # 7j pickled its agent from __main__
    sys.modules["__main__"].DistObjectAgent = p7j.DistObjectAgent
    with open(p7j.CKPT_DIR / "seed0.pkl", "rb") as fh:
        agent, world, _ = pickle.load(fh)
    frame, reward = world.frame_cache
    log = []  # per frame: {device: (patch set, obj set)}
    for _ in range(frames):
        a = agent.act(frame, reward)
        per = {}
        for k, p in zip(agent.lit_types, agent.lit_pos, strict=True):
            per.setdefault(int(p), [set(), set()])[0].add(int(k))
        for o, p in zip(agent.lit_obj, agent.lit_obj_pos, strict=True):
            per.setdefault(int(p), [set(), set()])[1].add(int(o))
        log.append(per)
        frame, reward, _ = world.step(a)
    widths = {"patch": agent.T.shape[1], "object": agent.O.shape[1], "shift": len(agent.D)}
    rows = []
    for N in (1, 10, 100, 1000):
        for bits_per in (p7j.FLOAT, 8):
            if N == 1 and bits_per == 8:
                continue
            total, windows = 0.0, 0
            for w0 in range(0, frames - N + 1, N):
                for _kind, idx, width in (
                    ("patch", 0, widths["patch"]),
                    ("object", 1, widths["object"]),
                    ("shift", 1, widths["shift"]),
                ):
                    sub = {v: set() for v in range(n)}
                    for f in log[w0 : w0 + N]:
                        for v, sets in f.items():
                            sub[v] |= sets[idx]
                    row = (
                        p7j.ID + width * bits_per + (p7j.FLOAT if bits_per == 8 else 0)
                    )  # + row scale
                    for v in order:
                        par = sheet.parent[v]
                        if par is not None:
                            if sub[v]:
                                total += p7j.HDR + len(sub[v]) * row
                            sub[par] |= sub[v]
                    k = len(sub[sheet.root])
                    if k:
                        total += (n - 1) * (p7j.HDR + k * row)
                windows += 1
            rows.append(
                {"N": N, "bits_per_value": bits_per, "sync_bits_per_frame": total / (windows * N)}
            )
            print(
                f"N={N:>5} {bits_per:>2}-bit: sync {total / (windows * N) / 1e6:8.3f} Mbit/frame",
                flush=True,
            )
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "phase7k_cost.csv", index=False)


def main() -> None:
    cmd = sys.argv[1]
    if cmd == "run":
        flags = sys.argv[4:]
        refresh = next((int(f[1:]) for f in flags if f.startswith("r")), 100)
        run(int(sys.argv[2]), int(sys.argv[3]), "q8" in flags, refresh)
    elif cmd == "cost":
        cost()
    elif cmd == "merge":
        df = pd.concat(pd.read_csv(f) for f in sorted(RESULTS_DIR.glob("phase7k_N*_s*.csv")))
        df.to_csv(RESULTS_DIR / "phase7k_sync.csv", index=False)
        late = df[df.step > 80_000].groupby(["sync", "seed"]).score.mean().unstack()
        print(late.round(3))
        print(df[df.step > 80_000].groupby("sync")[["score", "food", "hit"]].mean().round(3))
        print(df[df.step == STEPS].groupby("sync")[["patch_types", "object_types"]].mean())
    else:
        raise SystemExit(cmd)


if __name__ == "__main__":
    main()
