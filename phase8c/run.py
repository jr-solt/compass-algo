"""Phase 8c: coarse-to-fine addressing - waypoint chains instead of one deep point.

8a/8b could only address devices at radius <= 7: an MLP that emits a Poincare point at
radius r needs ~e^-r output precision. 8c tests whether the wall is the encoder's and
whether chaining shallow addresses removes it.

Step 0  diagnosis: no encoder. Route 7a's global greedy to every device's exact float64
        coordinate from random starts (reach by depth), then perturb that coordinate in
        the encoder's output space (tangent vector at the origin) by a relative error
        eps, to show what precision each depth needs.
Contract: chain w_0 = root -> w_1 -> ... -> w_L = t along s3d-ada's own BFS tree; w_k is
        the deepest ancestor of t (or t) within hyperbolic distance `step_radius` of
        w_{k-1}. Address a_k = position of w_k in w_{k-1}'s frame (radius <= 6). Chains
        shorter than K are padded with the origin: in its own frame a device owns the
        origin, so the padding is a stop token that costs no hops.
Frames: device v's frame is the boost taking v to the origin. Each device stores, per
        neighbour n, the Lorentz matrix M[v->n] (frame v -> frame n) and n's position in
        its own frame, computed in mpmath from the float64 embedding and rounded to
        float64. A packet carries its current target in the current device's frame,
        multiplies by M on every hop, and loads a_{k+1} (read in its own frame) when a
        leg stops. Greedy decisions compare cosh d = -<p, q>_L, isometry-invariant.
Encoder: MLP R^64 -> K points (exp_0 each), trained on per-level hyperbolic distance.
        Baseline: 8a's single global address, uncapped, same data and steps.
Sleep:  8a's sleep (16 new leaves, shifted old means) with chained addresses and 8b's
        best anchor (C+noise, sigma = 1 leaf std) applied per level, with level weights.

Run:     uv run python phase8c/run.py --seed N [--graphs hk mesh]
Outputs: phase8c/out/
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
import tomllib
from pathlib import Path

import mpmath as mp
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "out"
sys.path.insert(0, str(ROOT / "experiments"))
from phase7a_neural_overlay import Net  # noqa: E402
from phase7b_delaunay_check import tree_of  # noqa: E402

_spec = importlib.util.spec_from_file_location("p8a", ROOT / "phase8a" / "run.py")
p8a = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p8a)

GRAPHS = p8a.GRAPHS
TIE_REL = 1e-12
RAD_BINS = [0, 4, 7, 10, 14, 18, 22, 28]


# ------------------------------------------------------------------ geometry


def exact_den(X: np.ndarray) -> np.ndarray:
    """1 - |x|^2 of the float64 points, exactly (mpmath), then rounded: float64's own
    1 - sq has ~1e-4 relative error at radius 27."""
    mp.mp.dps = 50
    return np.array([float(1 - sum(mp.mpf(float(c)) ** 2 for c in x)) for x in X])


def rel_pos(xv, denv, P, denP):
    """Poincare position of P in v's frame (Mobius translation by -x_v), and its
    1 - |.|^2, by direct differences (no rim cancellation). Broadcasts."""
    d = P - xv
    dd = (d * d).sum(-1)
    s = dd + denv * denP
    q = (denv[..., None] * d - dd[..., None] * xv) / s[..., None]
    return q, denv * denP / s


def to_hyp(q, den):
    """Poincare (q, 1-|q|^2) -> hyperboloid (h0, hs)."""
    return np.concatenate([(2.0 / den - 1.0)[..., None], 2.0 * q / den[..., None]], -1)


def from_hyp(h):
    q = h[..., 1:] / (1.0 + h[..., :1])
    return q, 2.0 / (1.0 + h[..., 0])


def pdist(q1, d1, q2, d2):
    z = ((q1 - q2) ** 2).sum(-1) / (d1 * d2)
    return 2.0 * np.arcsinh(np.sqrt(np.maximum(z, 0.0)))


def lorentz_tables(net: Net, den: np.ndarray, dps: int):
    """M[v, j] = frame v -> frame nb[v, j] (4x4); NPOS[v, j] = nb[v, j] in v's frame."""
    mp.mp.dps = dps
    n, deg = net.nb.shape
    B, Bi = [], []
    for v in range(n):
        x = [mp.mpf(float(c)) for c in net.X[v]]
        dv = 1 - sum(c * c for c in x)
        h0 = (1 + sum(c * c for c in x)) / dv
        hs = [2 * c / dv for c in x]
        b, bi = mp.matrix(4, 4), mp.matrix(4, 4)
        b[0, 0] = bi[0, 0] = h0
        for i in range(3):
            b[0, i + 1] = b[i + 1, 0] = -hs[i]
            bi[0, i + 1] = bi[i + 1, 0] = hs[i]
            for j in range(3):
                b[i + 1, j + 1] = bi[i + 1, j + 1] = (i == j) + hs[i] * hs[j] / (1 + h0)
        B.append(b)
        Bi.append(bi)
    M = np.tile(np.eye(4), (n, deg, 1, 1))
    NPOS = np.zeros((n, deg, 4))
    NPOS[..., 0] = 1.0
    hcol = [Bi[v][:, 0] for v in range(n)]  # h_v (global hyperboloid point of v)
    for v in range(n):
        for j, u in enumerate(net.nb[v]):
            if u == v:
                continue  # padding
            m = B[u] * Bi[v]
            M[v, j] = np.array(m.tolist(), dtype=float)
            NPOS[v, j] = np.array((B[v] * hcol[u]).T.tolist()[0], dtype=float)
    return M, NPOS


class Frames:
    """Per-device local routing state: neighbours, their positions, relative isometries."""

    def __init__(self, net: Net, den: np.ndarray, dps: int):
        self.net, self.den, self.n = net, den, net.n
        self.nb = net.nb
        self.pad = net.nb == np.arange(net.n)[:, None]
        self.M, self.NPOS = lorentz_tables(net, den, dps)
        self.X = net.X

    def route(self, cur, q, track=None):
        """Strict greedy in local frames until every packet stops. q: hyperboloid
        target in cur's frame. track = (target_device array) -> per-hop error vs the
        exact position of that device in the current frame."""
        cur, q = cur.copy(), q.copy()
        hops = np.zeros(len(cur), dtype=np.int32)
        active = np.arange(len(cur))
        ties = {"stop_ties": 0, "choice_ties": 0}
        err = [] if track is not None else None
        for _ in range(4 * self.n):
            if active.size == 0:
                break
            c, qa = cur[active], q[active]
            P = self.NPOS[c]  # (a, deg, 4)
            ch = P[..., 0] * qa[:, None, 0] - (P[..., 1:] * qa[:, None, 1:]).sum(-1)
            ch[self.pad[c]] = np.inf
            j = ch.argmin(1)
            ar = np.arange(len(c))
            cb, cself = ch[ar, j], qa[:, 0]
            move = cb < cself
            ties["stop_ties"] += int(((~move) & np.isfinite(cb) &
                                      (np.abs(cb - cself) <= TIE_REL * cself)).sum())
            if move.any():
                ch2 = ch[move].copy()
                ch2[np.arange(move.sum()), j[move]] = np.inf
                ties["choice_ties"] += int((ch2.min(1) - cb[move] <=
                                            TIE_REL * cb[move]).sum())
            mv = active[move]
            Mm = self.M[c[move], j[move]]
            q[mv] = np.einsum("pij,pj->pi", Mm, q[mv])
            cur[mv] = self.nb[c[move], j[move]]
            hops[mv] += 1
            if track is not None and mv.size:
                t = track[mv]
                qe, de = rel_pos(self.X[cur[mv]], self.den[cur[mv]], self.X[t], self.den[t])
                qc, dc = from_hyp(q[mv])
                err.append(np.stack([hops[mv], pdist(qc, dc, qe, de),
                                     np.abs(lorentz_norm(q[mv]) + 1.0) / q[mv, 0] ** 2],
                                    1))
            active = mv
        assert active.size == 0, "local routing did not terminate"
        return cur, q, hops, ties, (np.concatenate(err) if err else None)


def lorentz_norm(h):
    return -h[:, 0] ** 2 + (h[:, 1:] ** 2).sum(1)


# ------------------------------------------------------------------ contract


def build_chains(net: Net, den: np.ndarray, parent: dict, root: int, R: float):
    """Waypoints along the tree path root -> t, greedy-farthest within R."""
    n = net.n
    chains, over = [], 0
    for t in range(n):
        path = [t]
        while parent[path[-1]] is not None:
            path.append(parent[path[-1]])
        path = path[::-1]  # root ... t
        assert path[0] == root
        ch, i = [root], 0
        while ch[-1] != t:
            w = ch[-1]
            rest = np.array(path[i + 1:])
            d = pdist(net.X[w], den[w], net.X[rest], den[rest])
            ok = np.nonzero(d <= R)[0]
            if ok.size == 0:
                over += 1
                k = 0
            else:
                k = ok.max()
            ch.append(int(rest[k]))
            i = i + 1 + k
        chains.append(ch)
    K = max(len(c) - 1 for c in chains)
    W = np.zeros((n, K + 1), dtype=np.int64)  # W[t, k] = w_k (padded with t)
    for t, c in enumerate(chains):
        W[t, : len(c)] = c
        W[t, len(c):] = t
    L = np.array([len(c) - 1 for c in chains])
    A = np.zeros((n, K, 3))
    DA = np.ones((n, K))
    for k in range(1, K + 1):
        q, dq = rel_pos(net.X[W[:, k - 1]], den[W[:, k - 1]], net.X[W[:, k]], den[W[:, k]])
        A[:, k - 1], DA[:, k - 1] = q, dq
    pad = np.arange(1, K + 1)[None, :] > L[:, None]
    A[pad], DA[pad] = 0.0, 1.0
    return W, A, DA, L, over


def all_frames(net: Net, den: np.ndarray):
    """POS[f, u] = u in f's frame (Poincare), DEN[f, u] its 1 - |.|^2 (n x n)."""
    return rel_pos(net.X[:, None, :], den[:, None], net.X[None, :, :], den[None, :])


def local_owner2(POS, DEN, f, y, dy):
    """Owner and runner-up of points y (frame f) over all devices; distances."""
    out_o = np.empty(len(y), dtype=np.int64)
    out_r = np.empty(len(y), dtype=np.int64)
    d1 = np.empty(len(y))
    d2 = np.empty(len(y))
    step = 2000
    for i in range(0, len(y), step):
        P, D = POS[f[i:i + step]], DEN[f[i:i + step]]
        k = ((y[i:i + step, None, :] - P) ** 2).sum(-1) / D
        part = np.argpartition(k, 1, axis=1)[:, :2]
        kk = np.take_along_axis(k, part, 1)
        o = np.argsort(kk, 1)
        part, kk = np.take_along_axis(part, o, 1), np.take_along_axis(kk, o, 1)
        dd = 2.0 * np.arcsinh(np.sqrt(kk / dy[i:i + step, None]))
        out_o[i:i + step], out_r[i:i + step] = part[:, 0], part[:, 1]
        d1[i:i + step], d2[i:i + step] = dd[:, 0], dd[:, 1]
    return out_o, out_r, d1, d2


def chain_stops(POS, DEN, root, Y, DY):
    """End-to-end chain resolution by local Voronoi owners: u_0 = root frame (the
    source converts a_1 from the root frame), u_k = owner of a_k in u_{k-1}'s frame."""
    P, K = Y.shape[:2]
    U = np.empty((P, K + 1), dtype=np.int64)
    U[:, 0] = root
    for k in range(K):
        U[:, k + 1] = local_owner2(POS, DEN, U[:, k], Y[:, k], DY[:, k])[0]
    return U


# ------------------------------------------------------------------ models


class MLPK(torch.nn.Module):
    def __init__(self, d_in, hidden, K, init_out):
        super().__init__()
        layers, prev = [], d_in
        for h in hidden:
            layers += [torch.nn.Linear(prev, h), torch.nn.Tanh()]
            prev = h
        last = torch.nn.Linear(prev, 3 * K)
        with torch.no_grad():
            last.weight.mul_(init_out)
            last.bias.zero_()
        self.net, self.K = torch.nn.Sequential(*layers, last), K

    def forward(self, x):
        return self.net(x).view(-1, self.K, 3)


def addr_k(model, x):
    with torch.no_grad():
        y, d = p8a.to_ball(model(torch.from_numpy(x)))
    return y.numpy(), d.numpy()


def train_chain(model, steps, lr0, lr1, batch, xs, A, DA, rng, sleep=None, nrng=None):
    """Adam on mean per-level hyperbolic distance. sleep = per-level C+noise hinge:
    dict(x, F (frames), own (pre-owner), cand (cand idx), POS, DEN, m, lam, w, sigma)."""
    opt = torch.optim.Adam(model.parameters(), lr=lr0)
    X, TA, TD = torch.from_numpy(xs), torch.from_numpy(A), torch.from_numpy(DA)
    n = len(xs)
    nan_steps, act_sum = 0, 0.0
    if sleep is not None:
        R = torch.from_numpy(sleep["x"])
        CP, CD = torch.from_numpy(sleep["cpos"]), torch.from_numpy(sleep["cden"])
        OWN = torch.from_numpy(sleep["own_slot"])
        w = torch.from_numpy(np.asarray(sleep["w"], dtype=float))
        nr = len(R)
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = p8a.lr_at(step, steps, lr0, lr1)
        idx = torch.from_numpy(rng.integers(n, size=batch))
        y, den = p8a.to_ball(model(X[idx]))
        loss = p8a.hdist(y, den, TA[idx], TD[idx]).mean()
        if sleep is not None and sleep["lam"] > 0:
            ri = torch.from_numpy(rng.integers(nr, size=min(batch // 2, nr)))
            xr = R[ri]
            if sleep["sigma"] > 0:
                eps = torch.from_numpy(nrng.normal(0.0, sleep["sigma"], tuple(xr.shape)))
                xr = torch.cat([xr, xr + eps])
                ri = torch.cat([ri, ri])
            yr, dr = p8a.to_ball(model(xr))  # (b, K, 3)
            cp, cd, own = CP[ri], CD[ri], OWN[ri]  # (b, K, C, 3), (b, K, C), (b, K)
            with torch.no_grad():
                kk = ((yr[:, :, None, :] - cp) ** 2).sum(-1) / cd
                kk.scatter_(2, own[..., None], float("inf"))
                comp = kk.argmin(2)
            g_own = torch.gather(cp, 2, own[..., None, None].expand(-1, -1, 1, 3))[:, :, 0]
            d_own = torch.gather(cd, 2, own[..., None])[..., 0]
            g_cmp = torch.gather(cp, 2, comp[..., None, None].expand(-1, -1, 1, 3))[:, :, 0]
            d_cmp = torch.gather(cd, 2, comp[..., None])[..., 0]
            h = torch.relu(p8a.hdist(yr, dr, g_own, d_own) - p8a.hdist(yr, dr, g_cmp, d_cmp)
                           + sleep["m"])
            act_sum += float((h > 0).double().mean())
            loss = loss + sleep["lam"] * (h * w).mean()
        if not torch.isfinite(loss):
            nan_steps += 1
            continue
        opt.zero_grad()
        loss.backward()
        opt.step()
    return {"nan_steps": nan_steps, "hinge_active_frac": act_sum / steps}


# ------------------------------------------------------------------ evaluation


def eval_chain(model, x, lab, tgt, W, POS, DEN, root, depth_t, r_t):
    """Encoder chain addresses -> per-level and end-to-end stops."""
    Y, DY = addr_k(model, x)
    t = tgt[lab]
    Wt = W[t]  # (P, K+1)
    U = chain_stops(POS, DEN, root, Y, DY)
    K = Y.shape[1]
    # independent per-level owner in the TRUE frame w_{k-1}
    own_true = np.stack([local_owner2(POS, DEN, Wt[:, k], Y[:, k], DY[:, k])[0]
                         for k in range(K)], 1)
    return {"Y": Y, "DY": DY, "U": U, "own_true": own_true, "t": t, "Wt": Wt,
            "ok": U[:, -1] == t, "depth": depth_t[t], "r": r_t[t]}


def level_tables(ev, L):
    """Per-level error, conditional error and propagation."""
    U, Wt, own_true = ev["U"], ev["Wt"], ev["own_true"]
    K = own_true.shape[1]
    Lt = L[ev["t"]]
    rows = []
    good_prev = np.ones(len(U), dtype=bool)
    first_bad = np.full(len(U), -1)
    for k in range(1, K + 1):
        real = Lt >= k  # a real waypoint, not the stop token
        indep_err = own_true[:, k - 1] != Wt[:, k]
        good = U[:, k] == Wt[:, k]
        cond = good_prev
        newly_bad = cond & ~good
        first_bad[newly_bad & (first_bad < 0)] = k
        for kind, msk in (("waypoint", real), ("stop", ~real)):
            if msk.sum() == 0:
                continue
            rows.append({
                "level": k, "kind": kind, "n": int(msk.sum()),
                "indep_err": float(indep_err[msk].mean()),
                "cond_err": float((~good[msk & cond]).mean()) if (msk & cond).any() else
                np.nan,
                "uncond_wrong": float((~good[msk]).mean()),
            })
        good_prev = good_prev & good
    prop = []
    for k in range(1, K + 1):
        m = first_bad == k
        if m.any():
            prop.append({"first_wrong_level": k, "n": int(m.sum()),
                         "final_correct_anyway": float(ev["ok"][m].mean())})
    return pd.DataFrame(rows), pd.DataFrame(prop)


def by_depth(ev, net_n, tgt_all_devices):
    d = pd.DataFrame({"t": ev["t"], "ok": ev["ok"], "depth": ev["depth"], "r": ev["r"]})
    per_dev = d.groupby("t").agg(acc=("ok", "mean"), depth=("depth", "first"),
                                 r=("r", "first"))
    per_dev["rbin"] = pd.cut(per_dev.r, RAD_BINS, right=False)
    return d, per_dev


# ------------------------------------------------------------------ step 0


def step0(net, den, depth, cfg, rng):
    c0 = cfg["step0"]
    n, ns = net.n, c0["n_starts"]
    r = p8a.radius_of(net.X)
    T = np.repeat(np.arange(n), ns)
    st = rng.integers(n, size=len(T))
    stop, hops, ties = p8a.route(net, net.X[T], st)
    ok = (stop == T).reshape(n, ns).all(1)
    rows = [{"eps": 0.0, "device": v, "reached_all_starts": bool(ok[v])} for v in range(n)]
    # encoder output space: tangent vector v = artanh|x| x/|x| (|v| = r/2)
    nx = np.linalg.norm(net.X, axis=1, keepdims=True)
    V = np.where(nx > 0, np.arctanh(np.minimum(nx, 1 - 1e-16)) / np.maximum(nx, 1e-300),
                 0.0) * net.X
    for eps in c0["eps_rel"]:
        g = rng.normal(size=(n * ns, 3))
        Vp = V[T] + eps * np.linalg.norm(V[T], axis=1, keepdims=True) * g / np.sqrt(3)
        nv = np.linalg.norm(Vp, axis=1, keepdims=True)
        Yp = np.tanh(nv) * Vp / np.maximum(nv, 1e-300)
        Yp = np.where(nv > 0, p8a.clamp(np.where(nv > 0, Yp, 0.5)), 0.0)
        sp, _, _ = p8a.route(net, Yp, st)
        okp = (sp == T).reshape(n, ns).mean(1)
        rows += [{"eps": eps, "device": v, "reached_frac": float(okp[v])} for v in range(n)]
    df = pd.DataFrame(rows)
    df["r"] = r[df.device]
    df["depth"] = np.array([depth[v] for v in range(n)])[df.device]
    summ = {"exact_reached_all": float(ok.mean()), "exact_hops_mean": float(hops.mean()),
            **ties}
    return df, summ


# ------------------------------------------------------------------ main


def run_graph(gname: str, cfg: dict, seed: int):
    t0 = time.perf_counter()
    gi = list(GRAPHS).index(gname)
    net = Net(GRAPHS[gname](p8a.N_DEV, p8a.GRAPH_SEED))
    rng = np.random.default_rng([seed, gi, 8])
    torch.manual_seed(seed)
    den = exact_den(net.X)
    nbrs, depth = tree_of(net.adj)
    root = next(v for v, d in depth.items() if d == 0)
    parent = {root: None}
    for v in range(net.n):
        for u in nbrs[v]:
            if depth[u] == depth[v] + 1:
                parent[u] = v
    r_dev = p8a.radius_of(net.X)
    dep = np.array([depth[v] for v in range(net.n)])
    res = {"graph": gname, "seed": seed, "max_radius": net.max_radius,
           "tree_depth": int(dep.max()), "root": root}
    print(f"\n=== {gname} seed {seed}: max r {net.max_radius:.1f}, depth {dep.max()}",
          flush=True)

    # ---- step 0
    s0df, s0 = step0(net, den, depth, cfg, rng)
    res["step0"] = s0
    print("  step0", s0, f"({time.perf_counter() - t0:.0f}s)", flush=True)

    # ---- contract + frames
    cc = cfg["chain"]
    W, A, DA, L, over = build_chains(net, den, parent, root, cc["step_radius"])
    K = A.shape[1]
    t1 = time.perf_counter()
    fr = Frames(net, den, cc["mp_dps"])
    POS, DEN = all_frames(net, den)
    res["contract"] = {"K": K, "chain_len_hist": np.bincount(L).tolist(),
                       "edges_over_R": over,
                       "addr_radius_max": float(p8a.radius_of(A.reshape(-1, 3)).max()),
                       "frames_seconds": time.perf_counter() - t1}
    print("  contract", res["contract"], flush=True)

    # ---- oracle chain routing: exact contract addresses, all devices, random sources
    ns = cc["oracle_starts"]
    T = np.repeat(np.arange(net.n), ns)
    src = rng.integers(net.n, size=len(T))
    orc = route_chain(fr, net, den, root, src, A[T], DA[T], W[T])
    gstop, ghops, _ = p8a.route(net, net.X[T], src)
    sp = net.hops[src, T]
    res["oracle"] = {
        "reached": float((orc["stop"] == T).mean()),
        "levels_hit": float((orc["U"] == W[T]).all(1).mean()),
        "global_greedy_reached": float((gstop == T).mean()),
        "hops_chain_mean": float(orc["hops"].mean()),
        "hops_global_mean": float(ghops.mean()),
        "stretch_chain_vs_sp": float(orc["hops"][sp > 0].sum() / sp[sp > 0].sum()),
        "stretch_global_vs_sp": float(ghops[sp > 0].sum() / sp[sp > 0].sum()),
        "comp_err_max": float(orc["err"][:, 1].max()),
        "comp_err_p99": float(np.quantile(orc["err"][:, 1], 0.99)),
        "lorentz_dev_max": float(orc["err"][:, 2].max()),
        "max_hops_per_route": int(orc["hops"].max()),
        **{f"orc_{k}": v for k, v in orc["ties"].items()},
    }
    hop_df = pd.DataFrame({"t": T, "depth": dep[T], "r": r_dev[T], "chain": orc["hops"],
                           "global": ghops, "sp": sp})
    err_df = pd.DataFrame(orc["err"], columns=["hop", "err", "lorentz_dev"])
    print("  oracle", res["oracle"], f"({time.perf_counter() - t0:.0f}s)", flush=True)

    # ---- data, encoders
    dc, mc = cfg["data"], cfg["model"]
    mix = p8a.Mixture(dc, rng)
    n_old = len(mix.means)
    # leaf -> device: 8a's draw (distinct devices for old + new leaves) but from ALL
    # devices, no radius cap; reachability is estimated over these sampled targets
    tgt_all = rng.choice(net.n, size=n_old + cfg["sleep"]["n_new"], replace=False)
    tgt = tgt_all[:n_old]
    old = np.arange(n_old)
    x_tr, l_tr = mix.sample(old, dc["train_per_cluster"])
    x_te, l_te = mix.sample(old, dc["test_per_cluster"])

    # baseline: 8a's single global address, uncapped
    t2 = time.perf_counter()
    base = p8a.MLP(dc["dim"], mc["hidden"], mc["init_out_scale"]).double()
    p8a.train(base, mc["pre_steps"], mc["lr"], mc["lr_final"], mc["batch"], x_tr,
              net.X[tgt[l_tr]], net.den[tgt[l_tr]], rng)
    yb, _ = p8a.addresses(base, x_te)
    sb, _, _ = p8a.route(net, yb, rng.integers(net.n, size=len(yb)))
    base_ok = sb == tgt[l_te]
    res["baseline_seconds"] = time.perf_counter() - t2

    # chained encoder
    t3 = time.perf_counter()
    model = MLPK(dc["dim"], mc["hidden"], K, mc["init_out_scale"]).double()
    st1 = train_chain(model, mc["pre_steps"], mc["lr"], mc["lr_final"], mc["batch"], x_tr,
                      A[tgt[l_tr]], DA[tgt[l_tr]], rng)
    ev = eval_chain(model, x_te, l_te, tgt, W, POS, DEN, root, dep, r_dev)
    res["chain_seconds"] = time.perf_counter() - t3
    lv, prop = level_tables(ev, L)
    acc = pd.DataFrame({"t": ev["t"], "chain_ok": ev["ok"], "base_ok": base_ok,
                        "depth": ev["depth"], "r": ev["r"]})
    per_dev = acc.groupby("t").agg(chain=("chain_ok", "mean"), base=("base_ok", "mean"),
                                   depth=("depth", "first"), r=("r", "first"))
    # cell margin of each target's EXACT address per level, in the true frame w_{k-1}:
    # d(nearest competitor) - d(owner); small margins need precise encoder outputs
    ut = np.unique(tgt)
    mg = np.full((len(ut), K), np.inf)
    for k in range(K):
        o, _, d1, d2 = local_owner2(POS, DEN, W[ut, k], A[ut, k], DA[ut, k])
        assert (o == W[ut, k + 1]).all(), "exact address not owned by its waypoint"
        mg[:, k] = d2 - d1
    first_err = (ev["U"][:, 1:] != ev["Wt"][:, 1:])
    lvl_err = pd.DataFrame(first_err, columns=[f"wrong_l{k + 1}" for k in range(K)])
    lvl_err["t"] = ev["t"]
    lvl_err = lvl_err.groupby("t").mean()
    margins = pd.DataFrame({"t": ut, "margin_l1": mg[:, 0], "margin_min": mg.min(1),
                            "chain_len": L[ut]}).set_index("t")
    per_dev = per_dev.join(margins).join(lvl_err)
    thr = cfg["reach_threshold"]
    sh = per_dev.r <= cfg["shallow_radius"]
    res["encoders"] = {
        "chain_acc": float(ev["ok"].mean()), "base_acc": float(base_ok.mean()),
        "chain_reachable": float((per_dev.chain >= thr).mean()),
        "base_reachable": float((per_dev.base >= thr).mean()),
        "chain_reachable_50": float((per_dev.chain >= 0.5).mean()),
        "base_reachable_50": float((per_dev.base >= 0.5).mean()),
        "chain_acc_shallow": float(acc[acc.r <= cfg["shallow_radius"]].chain_ok.mean()),
        "chain_acc_deep": float(acc[acc.r > cfg["shallow_radius"]].chain_ok.mean()),
        "base_acc_shallow": float(acc[acc.r <= cfg["shallow_radius"]].base_ok.mean()),
        "base_acc_deep": float(acc[acc.r > cfg["shallow_radius"]].base_ok.mean()),
        "shallow_devices": int(sh.sum()), "deep_devices": int((~sh).sum()),
        "nan_steps": st1["nan_steps"],
        "nan_outputs": int(np.isnan(ev["Y"]).sum()),
        "addr_radius_max": float(p8a.radius_of(ev["Y"].reshape(-1, 3)).max()),
    }
    print("  encoders", res["encoders"], f"({time.perf_counter() - t0:.0f}s)", flush=True)

    # routing check on a sample: real chain routing == local-owner composition
    m = rng.choice(len(x_te), size=min(cc["route_sample"], len(x_te)), replace=False)
    rs = route_chain(fr, net, den, root, rng.integers(net.n, size=len(m)), ev["Y"][m],
                     ev["DY"][m], None)
    res["route_check"] = {"n": len(m), "stop_eq_owner_chain": float(
        (rs["stop"] == ev["U"][m, -1]).mean()),
        "levels_eq": float((rs["U"] == ev["U"][m]).all(1).mean()), **rs["ties"]}
    print("  route check", res["route_check"], flush=True)

    # ---- sleep with chained addresses
    sl_rows, lvl_rows = [], []
    if cfg["run_sleep"]:
        sl_rows, lvl_rows = sleep_block(cfg, seed, gi, mix, model, tgt_all, old, x_te, l_te,
                                        ev,
                                        W, A, DA, L, POS, DEN, root, dep, r_dev, K)
    res["seconds"] = time.perf_counter() - t0
    print(f"  total {res['seconds']:.0f}s", flush=True)
    return {"res": res, "step0": s0df.assign(graph=gname), "lv": lv.assign(graph=gname),
            "prop": prop.assign(graph=gname), "per_dev": per_dev.reset_index().assign(
                graph=gname), "hops": hop_df.assign(graph=gname),
            "err": err_df.assign(graph=gname), "sleep": sl_rows, "sleep_lv": lvl_rows}


def route_chain(fr, net, den, root, src, Y, DY, Wt):
    """Leg-by-leg routing. Leg 1: a_1 is a root-frame point at radius <= 6, i.e. a
    shallow GLOBAL point, so 7a's global greedy (each device knows its own and its
    neighbours' coordinates) routes to it with full float64 precision. Legs >= 2: a_k is
    read in the current device's frame and carried through the per-edge Lorentz
    matrices. (Carrying leg 1 through local frames instead fails: a deep source sees
    the target 18-33 units away and long hub edges amplify rounding by ~e^(l+d); see
    RESULTS.) Wt (true waypoints) only for composition-error tracking."""
    P, K = Y.shape[:2]
    U = np.empty((P, K + 1), dtype=np.int64)
    U[:, 0] = root
    cur, hops, t1 = p8a.route(net, Y[:, 0], src)
    hops = hops.astype(np.int64)
    ties = {"stop_ties": t1["stop_ties"], "choice_ties": t1["choice_ties"]}
    U[:, 1] = cur
    errs = []
    for k in range(1, K):
        q = to_hyp(Y[:, k], DY[:, k])
        tr = Wt[:, k + 1] if Wt is not None else None
        cur, q, h, t, e = fr.route(cur, q, track=tr)
        hops += h
        for kk in ties:
            ties[kk] += t[kk]
        if e is not None:
            errs.append(e)
        U[:, k + 1] = cur
    return {"stop": cur, "U": U, "hops": hops, "ties": ties,
            "err": np.concatenate(errs) if errs else np.zeros((1, 3))}


def level_weights(name: str, K: int) -> np.ndarray:
    """Per-level anchor weights, mean 1: uniform, shallow-heavy (K..1), deep-heavy (1..K)."""
    if name == "none":
        return np.zeros(K)
    w = {"uniform": np.ones(K), "shallow": np.arange(K, 0, -1.0),
         "deep": np.arange(1.0, K + 1)}[name]
    return w / w.mean()


def sleep_block(cfg, seed, gi, mix, model, tgt_all, old, x_te, l_te, ev_te, W, A, DA, L,
                POS, DEN, root, dep, r_dev, K):
    sc, dc, mc = cfg["sleep"], cfg["data"], cfg["model"]
    tgt = tgt_all[: len(old)]
    x_rb, l_rb = mix.sample(old, sc["replay_per_cluster"])
    ev_rb = eval_chain(model, x_rb, l_rb, tgt, W, POS, DEN, root, dep, r_dev)
    # per-level anchor data: frame = true w_{k-1}; owner = pre-sleep owner there;
    # candidates = the n_cand devices nearest to the pre-sleep address in that frame
    F = ev_rb["Wt"][:, :K]
    nc = sc["n_cand"]
    cpos = np.empty((len(x_rb), K, nc, 3))
    cden = np.empty((len(x_rb), K, nc))
    own_slot = np.empty((len(x_rb), K), dtype=np.int64)
    for k in range(K):
        for i in range(0, len(x_rb), 1000):
            f = F[i:i + 1000, k]
            P, D = POS[f], DEN[f]
            kk = ((ev_rb["Y"][i:i + 1000, k, None, :] - P) ** 2).sum(-1) / D
            near = np.argsort(kk, 1)[:, :nc]
            cpos[i:i + 1000, k] = np.take_along_axis(P, near[..., None], 1)
            cden[i:i + 1000, k] = np.take_along_axis(D, near, 1)
            own_slot[i:i + 1000, k] = 0  # nearest = pre-sleep owner
    pre_state = {k: v.clone() for k, v in model.state_dict().items()}
    new = mix.add_leaves(sc["n_new"])
    base_means = mix.means.copy()
    shift_dir = np.random.default_rng([seed, 7]).normal(0, dc["level_scales"][2],
                                                        (len(old), dc["dim"]))
    rows, lrows = [], []
    for shift in sc["shifts"]:
        sk = int(round(shift * 1000))
        means = base_means.copy()
        means[old] += shift * shift_dir
        mix.rng = np.random.default_rng([seed, gi, 13, sk])
        x_s, l_s = mix.sample(np.concatenate([old, new]), dc["train_per_cluster"], means)
        x_nt, l_nt = mix.sample(new, dc["test_per_cluster"], means)
        for cname, wname in sc["conditions"].items():
            w = level_weights(wname, K)
            model.load_state_dict(pre_state)
            torch.manual_seed(seed + 11)
            t0 = time.perf_counter()
            st = train_chain(model, sc["steps"], sc["lr"], mc["lr_final"], mc["batch"], x_s,
                             A[tgt_all[l_s]], DA[tgt_all[l_s]],
                             np.random.default_rng([seed, 11, sk]),
                             sleep={"x": x_rb, "cpos": cpos, "cden": cden,
                                    "own_slot": own_slot, "m": sc["margin"],
                                    "lam": 0.0 if wname == "none" else sc["lam"], "w": w,
                                    "sigma": sc["sigma"] * sc["leaf_std"]},
                             nrng=np.random.default_rng([seed, 17, sk]))
            secs = time.perf_counter() - t0
            e_rb = eval_chain(model, x_rb, l_rb, tgt, W, POS, DEN, root, dep, r_dev)
            e_te = eval_chain(model, x_te, l_te, tgt, W, POS, DEN, root, dep, r_dev)
            e_nt = eval_chain(model, x_nt, l_nt, tgt_all, W, POS, DEN, root, dep, r_dev)
            row = {"graph": cfg["_g"], "seed": seed, "shift": shift, "condition": cname,
                   "e2e_flip_replay": float((e_rb["U"][:, -1] != ev_rb["U"][:, -1]).mean()),
                   "e2e_flip_heldout": float((e_te["U"][:, -1] != ev_te["U"][:, -1]).mean()),
                   "old_acc_heldout": float(e_te["ok"].mean()),
                   "new_acc": float(e_nt["ok"].mean()), "seconds": secs, **st,
                   "nan_outputs": int(np.isnan(e_te["Y"]).sum())}
            rows.append(row)
            Lr, Lh = L[ev_rb["t"]], L[ev_te["t"]]
            for k in range(K):
                for nm, a, b, Lx in (("replay", ev_rb, e_rb, Lr), ("heldout", ev_te, e_te, Lh)):
                    flip = a["own_true"][:, k] != b["own_true"][:, k]
                    drift = pdist(a["Y"][:, k], a["DY"][:, k], b["Y"][:, k], b["DY"][:, k])
                    for kind, msk in (("waypoint", Lx >= k + 1), ("stop", Lx < k + 1)):
                        if msk.any():
                            lrows.append({"graph": cfg["_g"], "seed": seed, "shift": shift,
                                          "condition": cname, "set": nm, "level": k + 1,
                                          "kind": kind, "n": int(msk.sum()),
                                          "flip": float(flip[msk].mean()),
                                          "drift": float(drift[msk].mean())})
            print(f"    sleep {cfg['_g']} shift {shift} {cname}: "
                  f"e2e held {row['e2e_flip_heldout']:.4f} replay "
                  f"{row['e2e_flip_replay']:.4f} new {row['new_acc']:.3f} ({secs:.0f}s)",
                  flush=True)
    return rows, lrows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "config.toml"))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--graphs", nargs="*")
    ap.add_argument("--no-sleep", action="store_true")
    args = ap.parse_args()
    cfg = tomllib.loads(Path(args.config).read_text())
    if args.no_sleep:
        cfg["run_sleep"] = False
    torch.set_num_threads(cfg["torch_threads"])
    OUT.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    outs = []
    for g in args.graphs or cfg["graphs"]:
        cfg["_g"] = g
        outs.append(run_graph(g, cfg, args.seed))
    s = args.seed
    for key in ("lv", "prop", "per_dev", "hops", "err", "step0"):
        pd.concat([o[key] for o in outs]).to_csv(OUT / f"{key}_seed{s}.csv.gz", index=False)
    if cfg["run_sleep"]:
        pd.DataFrame([r for o in outs for r in o["sleep"]]).to_csv(
            OUT / f"sleep_seed{s}.csv", index=False)
        pd.DataFrame([r for o in outs for r in o["sleep_lv"]]).to_csv(
            OUT / f"sleep_levels_seed{s}.csv", index=False)
    (OUT / f"summary_seed{s}.json").write_text(json.dumps(
        {"seed": s, "graphs": [o["res"] for o in outs],
         "seconds": time.perf_counter() - t0}, indent=1, default=float))
    print(f"total {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
