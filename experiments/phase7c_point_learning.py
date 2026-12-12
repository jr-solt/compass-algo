"""Phase 7c: does learning by moving synapse target points beat weights-only?

Substrate: mesh1k from 7a (1,000 devices, s3d-ada, Delaunay per 7b), 10 neurons per
device. A synapse is (point, weight) stored at the presynaptic neuron. Delivery:
the point's Voronoi device (guaranteed by 7b), then that device's nearest local
neuron (each neuron sits 0.05 from its device, so neurons own sub-cells).

Task: cell assemblies (groups that fire together), learned from activity alone.
  * each step one assembly is cued: a random 60% of its members fire, plus 0.3% of all
    neurons fire as noise;
  * Hebbian weights: pre & post active -> w += eta; pre active, post silent ->
    w -= eta/4; w in [0, 1];
  * every T steps, synapses with w < prune are *moved* (rule depends on condition)
    and reset to w0.
Assemblies are either `random` (members scattered over devices) or `spatial`
(members = neurons on a physically contiguous cluster of mesh devices, like sensors
watching the same patch).

Conditions (same fan-out K for all):
  fixed      weights only; points never move
  random     move = jump to a uniformly random neuron (standard synaptic turnover)
  drift      move = random geometric step of about one cell (pure local exploration)
  copy       move = jump to the address of a neuron that recently spiked into the
             presynaptic neuron while it was active (address arrives in the packet;
             each neuron keeps its last BUF such sources and skips ones it already
             targets - a single 'last source' slot collapsed fan-out onto 1 partner)
  toward     move = halfway along the geodesic from the current point to that address
  dense      reference: fixed, K = 200 (10x the budget)

Metrics: fraction of synapses (and of weight) landing on assembly mates (chance
~0.5%), and pattern completion AUC: cue 30% of an assembly, rank every other neuron by
summed incoming weight from the cue; AUC of members vs non-members (chance 0.5).

Run: uv run python experiments/phase7c_point_learning.py [seeds...]   (default 1 2 3)
     uv run python experiments/phase7c_point_learning.py 0   (merge per-seed files)
Results: results/phase7c_point_learning.csv
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from phase7a_neural_overlay import Net, mesh_graph  # sibling experiment module
from scipy.cluster.vq import kmeans2
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
SEED = 42
PER_DEV = 10
K = 20
STEPS = 10_000
EVAL_EVERY = 2_000
CUE_FRAC, NOISE_FRAC, TEST_CUE = 0.6, 0.003, 0.3
ETA, W0, PRUNE, T_MOVE = 0.1, 0.15, 0.05, 50
N_ASSEMBLIES = 200
BUF = 16
MAX_NORM = 1.0 - 1e-12


def mobius_add(x, y):
    xy = (x * y).sum(-1, keepdims=True)
    xx = (x * x).sum(-1, keepdims=True)
    yy = (y * y).sum(-1, keepdims=True)
    return ((1 + 2 * xy + yy) * x + (1 - xx) * y) / (1 + 2 * xy + xx * yy)


def clamp(y):
    n = np.linalg.norm(y, axis=-1, keepdims=True)
    return np.where(n > MAX_NORM, y * (MAX_NORM / n), y)


def unit(rng, k):
    v = rng.normal(size=(k, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def step_toward(p, q, frac):
    """Point at fraction `frac` of the geodesic from p to q (row-wise)."""
    z = mobius_add(-p, q)
    nz = np.linalg.norm(z, axis=1, keepdims=True)
    nz_safe = np.maximum(nz, 1e-300)
    zf = np.tanh(frac * np.arctanh(np.minimum(nz, MAX_NORM))) * z / nz_safe
    return clamp(mobius_add(p, zf))


class World:
    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)
        self.net = Net(mesh_graph(1_000, SEED))
        X = self.net.X
        self.n_dev = len(X)
        self.N = self.n_dev * PER_DEV
        dev_of = np.repeat(np.arange(self.n_dev), PER_DEV)
        off = unit(self.rng, self.N) * np.tanh(0.05 / 2)
        self.NP = clamp(mobius_add(X[dev_of], off))  # neuron positions
        self.np_den = 1 - (self.NP**2).sum(1)
        self.dev_of = dev_of
        edges = np.array(list(self.net.g.edges()))
        a, b = X[edges[:, 0]], X[edges[:, 1]]
        z = np.linalg.norm(mobius_add(-a, b), axis=1)
        self.edge_len = float(np.median(2 * np.arctanh(np.minimum(z, MAX_NORM))))
        self.pos2d = np.array([self.net.g.nodes[i]["pos"] for i in range(self.n_dev)])

    def receivers(self, P: np.ndarray) -> np.ndarray:
        """Point -> Voronoi device -> nearest neuron on it."""
        X, den = self.net.X, self.net.den
        out = np.empty(len(P), dtype=np.int64)
        step = 2_000
        for i in range(0, len(P), step):
            p = P[i : i + step]
            dk = ((p[:, None, :] - X[None]) ** 2).sum(-1) / den[None]
            dev = dk.argmin(1)
            cand = dev[:, None] * PER_DEV + np.arange(PER_DEV)[None]
            nk = ((p[:, None, :] - self.NP[cand]) ** 2).sum(-1) / self.np_den[cand]
            out[i : i + step] = cand[np.arange(len(p)), nk.argmin(1)]
        return out

    def assemblies(self, kind: str) -> list[np.ndarray]:
        if kind == "random":
            perm = self.rng.permutation(self.N)
            return list(np.array_split(perm, N_ASSEMBLIES))
        _, lab = kmeans2(self.pos2d, N_ASSEMBLIES, seed=int(self.rng.integers(1 << 31)), minit="++")
        groups = []
        for c in range(N_ASSEMBLIES):
            devs = np.flatnonzero(lab == c)
            if devs.size:
                groups.append((devs[:, None] * PER_DEV + np.arange(PER_DEV)).ravel())
        return groups


def evaluate(w_, pre, post, W, groups, member, rng):
    mates = member[pre] == member[post]
    aucs = []
    for g in rng.choice(len(groups), min(50, len(groups)), replace=False):
        grp = groups[g]
        cue = rng.choice(grp, max(1, int(TEST_CUE * len(grp))), replace=False)
        in_cue = np.zeros(w_.N, bool)
        in_cue[cue] = True
        sel = in_cue[pre]
        drive = np.bincount(post[sel], weights=W[sel], minlength=w_.N)
        cand = ~in_cue
        lab = member[cand] == g
        if lab.sum() == 0:
            continue
        r = rankdata(drive[cand])
        n1, n0 = lab.sum(), (~lab).sum()
        aucs.append((r[lab].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    return {
        "mate_frac": float(mates.mean()),
        "mate_weight_frac": float(W[mates].sum() / max(W.sum(), 1e-12)),
        "auc": float(np.mean(aucs)),
    }


def run(w_: World, kind: str, cond: str, seed: int, rows: list):
    rng = np.random.default_rng(seed)
    groups = w_.groups[kind]
    member = np.empty(w_.N, dtype=np.int64)
    for g, grp in enumerate(groups):
        member[grp] = g
    k = 200 if cond == "dense" else K
    pre = np.repeat(np.arange(w_.N), k)
    tgt = rng.integers(0, w_.N - 1, size=w_.N * k)
    tgt += tgt >= pre
    P = w_.NP[tgt].copy()
    post = w_.receivers(P)
    assert (post == tgt).mean() > 0.999, (post == tgt).mean()
    W = np.full(len(pre), W0)
    src_buf = np.full((w_.N, BUF), -1)  # recent neurons that spiked into me as I fired
    src_ptr = np.zeros(w_.N, dtype=np.int64)
    moves = 0
    t0 = time.perf_counter()
    for step in range(1, STEPS + 1):
        grp = groups[int(rng.integers(len(groups)))]
        active = np.zeros(w_.N, bool)
        active[rng.choice(grp, max(1, int(CUE_FRAC * len(grp))), replace=False)] = True
        active[rng.random(w_.N) < NOISE_FRAC] = True
        act_idx = np.flatnonzero(active)
        s = (act_idx[:, None] * k + np.arange(k)[None]).ravel()  # synapses of active pre
        both = active[post[s]]
        W[s] = np.clip(W[s] + np.where(both, ETA, -ETA / 4), 0.0, 1.0)
        hit = s[both]
        if hit.size:  # each post records one co-firing source this step
            order = hit[rng.permutation(hit.size)]
            _, first = np.unique(post[order], return_index=True)
            rec, src_ = post[order[first]], pre[order[first]]
            src_buf[rec, src_ptr[rec] % BUF] = src_
            src_ptr[rec] += 1
        if cond in ("fixed", "dense") or step % T_MOVE:
            pass
        else:
            weak = np.flatnonzero(W < PRUNE)
            if weak.size:
                moves += weak.size
                owner = pre[weak]
                src = src_buf[owner, rng.integers(0, BUF, weak.size)]
                cur = post.reshape(-1, k)[owner]  # owner's current targets
                src[(cur == src[:, None]).any(1) | (src == owner)] = -1
                if cond == "random":
                    newt = rng.integers(0, w_.N, size=weak.size)
                    P[weak] = w_.NP[newt]
                elif cond == "drift":
                    v = unit(rng, weak.size) * np.tanh(w_.edge_len / 2)
                    P[weak] = clamp(mobius_add(P[weak], v))
                else:  # copy / toward; fall back to random when no source is known
                    has = src >= 0
                    tgt_pts = np.where(
                        has[:, None],
                        w_.NP[np.maximum(src, 0)],
                        w_.NP[rng.integers(0, w_.N, weak.size)],
                    )
                    P[weak] = tgt_pts if cond == "copy" else step_toward(P[weak], tgt_pts, 0.5)
                post[weak] = w_.receivers(P[weak])
                selfloop = post[weak] == pre[weak]  # never deliver to yourself
                if selfloop.any():
                    ws = weak[selfloop]
                    P[ws] = w_.NP[rng.integers(0, w_.N, ws.size)]
                    post[ws] = w_.receivers(P[ws])
                W[weak] = W0
        if step % EVAL_EVERY == 0:
            m = evaluate(w_, pre, post, W, groups, member, rng)
            rows.append(
                {
                    "task": kind,
                    "condition": cond,
                    "seed": seed,
                    "step": step,
                    "fanout": k,
                    "moves_per_synapse": moves / len(pre),
                    "distinct_targets_per_neuron": float(
                        np.mean(
                            [len(np.unique(post[i * k : (i + 1) * k])) for i in range(0, w_.N, 50)]
                        )
                    ),
                    **m,
                }
            )
    r = rows[-1]
    print(
        f"{kind:7s} {cond:6s} seed {seed}: mates {r['mate_frac']:.3f} "
        f"(weight {r['mate_weight_frac']:.3f}) AUC {r['auc']:.3f} "
        f"moves/syn {r['moves_per_synapse']:.1f} | {time.perf_counter() - t0:.0f}s"
    )


def main() -> None:
    import sys

    RESULTS_DIR.mkdir(exist_ok=True)
    seeds = [int(a) for a in sys.argv[1:]] or [1, 2, 3]
    if seeds == [0]:  # aggregate per-seed files
        df = pd.concat(pd.read_csv(f) for f in sorted(RESULTS_DIR.glob("phase7c_seed*.csv")))
        df.to_csv(RESULTS_DIR / "phase7c_point_learning.csv", index=False)
        summarize(df)
        return
    rows: list = []
    for seed in seeds:
        w_ = World(SEED + seed)
        w_.groups = {"random": w_.assemblies("random"), "spatial": w_.assemblies("spatial")}
        if seed == 1:
            sizes = [len(g) for g in w_.groups["spatial"]]
            print(
                f"neurons {w_.N}, median edge length {w_.edge_len:.2f}, spatial assembly "
                f"size median {int(np.median(sizes))} (min {min(sizes)}, max {max(sizes)})"
            )
        for kind in ("random", "spatial"):
            for cond in ("fixed", "random", "drift", "copy", "toward", "dense"):
                run(w_, kind, cond, SEED + 100 * seed, rows)
        pd.DataFrame([r for r in rows if r["seed"] == SEED + 100 * seed]).to_csv(
            RESULTS_DIR / f"phase7c_seed{seed}.csv", index=False
        )
    summarize(pd.DataFrame(rows))


def summarize(df: pd.DataFrame) -> None:
    final = df[df.step == STEPS]
    print(f"\nfinal (mean +- sd over {df.seed.nunique()} seeds):")
    print(
        final.groupby(["task", "condition"])[
            ["mate_frac", "mate_weight_frac", "auc", "moves_per_synapse"]
        ]
        .agg(["mean", "std"])
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()
