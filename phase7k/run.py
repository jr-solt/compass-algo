"""Phase 7k: routing-stable consolidation.

Hypothesis (user, 2026-12-12). Parts of a neural overlay talk by sending ADDRESSES
(points in hyperbolic space), not activation vectors. Each device owns the region of
points where greedy routing stops at it. If a part is retrained ("sleep", backprop
allowed), drift that stays inside a region is harmless; only drift across a region
boundary breaks things. An anchor term on replayed inputs during retraining should
keep old inputs routing to the same devices.

Reused, unchanged: the Phase 7a substrates (`hk_graph`, `mesh_graph`), its `Net`
(s3d-ada embedding in the 3D Poincare ball, padded neighbour table, strict-greedy
next-hop rule) and the Phase 7b bisector sampler. `route()` below is a batched walk
of exactly `Net.next_hop`'s rule (asserted equal on 200 points per graph).

Step 0  go/no-go: do greedy stops depend on the start device?
Step 1  contract: hierarchical Gaussian mixture in R^64 (64 leaves), each leaf mapped
        to a fixed device address; an MLP f: R^64 -> H^3 trained on hyperbolic distance.
Step 2  sleep: 16 new leaves + old means shifted; conditions A (no anchor),
        B (distance anchor on a replay buffer), C (region hinge, margin sweep).

Run:     uv run python phase7k/run.py [--config phase7k/config.toml] [--seed N]
Outputs: phase7k/out/ (CSV + JSON) and phase7k/flip_vs_margin.png
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "experiments"))
from phase7a_neural_overlay import Net, hk_graph, mesh_graph  # noqa: E402
from phase7b_delaunay_check import Emb, sample_bisector, tree_of  # noqa: E402

OUT = HERE / "out"
GRAPHS = {"hk": hk_graph, "mesh": mesh_graph}
N_DEV = 1_000
GRAPH_SEED = 42  # 7a's substrate seed; the experiment seed never touches the network
TIE_REL = 1e-12
EDGE_EPS = 1e-10  # "near the edge of the ball": 1 - |y| < this (radius > ~23.7)
MARGIN_BINS = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, np.inf]
STEP0_BINS = [0.0, 1e-9, 1e-6, 1e-3, 1e-1, 1.0, np.inf]


# ------------------------------------------------------------ geometry / routing


def keys_all(net: Net, Y: np.ndarray) -> np.ndarray:
    """(P, n) keys |x_j - y_i|^2 / (1 - |x_j|^2) by direct differences (7b lesson)."""
    out = np.empty((len(Y), net.n))
    step = 2_000
    for i in range(0, len(Y), step):
        diff = Y[i : i + step, None, :] - net.X[None, :, :]
        out[i : i + step] = (diff * diff).sum(-1) / net.den[None, :]
    return out


def key_to_dist(k: np.ndarray, den_y: np.ndarray) -> np.ndarray:
    """Hyperbolic distance from a key: cosh d = 1 + 2k/den_y, d = 2 asinh(sqrt(k/den_y))."""
    return 2.0 * np.arcsinh(np.sqrt(np.maximum(k, 0.0) / den_y))


def den_of(Y: np.ndarray) -> np.ndarray:
    return 1.0 - (Y * Y).sum(1)


def nearest2(net: Net, Y: np.ndarray, den_y: np.ndarray | None = None):
    """Voronoi owner, runner-up, and their hyperbolic distances."""
    if den_y is None:
        den_y = den_of(Y)
    K = keys_all(net, Y)
    part = np.argpartition(K, 1, axis=1)[:, :2]
    kk = np.take_along_axis(K, part, 1)
    o = np.argsort(kk, 1)
    part = np.take_along_axis(part, o, 1)
    kk = np.take_along_axis(kk, o, 1)
    d = key_to_dist(kk, den_y[:, None])
    return part[:, 0], part[:, 1], d[:, 0], d[:, 1]


def route(net: Net, Y: np.ndarray, starts: np.ndarray):
    """Batched strict greedy toward points Y from `starts`: Net.next_hop's rule.

    Returns (stop device, hops, tie stats). Ties logged: a stop decided by a
    neighbour whose key equals the current key within TIE_REL ("stop ties"), and a
    move whose best two neighbours are within TIE_REL ("choice ties")."""
    cur = starts.astype(np.int64).copy()
    hops = np.zeros(len(Y), dtype=np.int32)
    active = np.arange(len(Y))
    stop_ties = choice_ties = exact_ties = 0
    for _ in range(4 * net.n):
        if active.size == 0:
            break
        c, y = cur[active], Y[active]
        kc = ((net.X[c] - y) ** 2).sum(1) / net.den[c]
        nbs = net.nb[c]
        kn = ((net.X[nbs] - y[:, None, :]) ** 2).sum(2) / net.den[nbs]
        j = kn.argmin(1)
        ar = np.arange(len(c))
        kb = kn[ar, j]
        move = kb < kc
        not_self = nbs[ar, j] != c
        stop_ties += int(((~move) & not_self & (np.abs(kb - kc) <= TIE_REL * kc)).sum())
        exact_ties += int(((~move) & not_self & (kb == kc)).sum())
        if move.any():
            kn2 = kn[move].copy()
            kn2[np.arange(move.sum()), j[move]] = np.inf
            nb2 = nbs[move]
            # a second neighbour only counts if it is a different device (padding = self)
            kn2[nb2 == c[move][:, None]] = np.inf
            choice_ties += int((kn2.min(1) - kb[move] <= TIE_REL * kb[move]).sum())
        cur[active[move]] = nbs[ar, j][move]
        hops[active[move]] += 1
        active = active[move]
    assert active.size == 0, "routing did not terminate"
    return cur, hops, {"stop_ties": stop_ties, "exact_ties": exact_ties,
                       "choice_ties": choice_ties}


def route_reference(net: Net, y: np.ndarray, start: int) -> int:
    nh = net.next_hop(y)
    cur = start
    while nh[cur] != cur:
        cur = int(nh[cur])
    return cur


def mobius_add(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    xy = (x * y).sum(-1, keepdims=True)
    xx = (x * x).sum(-1, keepdims=True)
    yy = (y * y).sum(-1, keepdims=True)
    return ((1 + 2 * xy + yy) * x + (1 - xx) * y) / (1 + 2 * xy + xx * yy)


def clamp(Y: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(Y, axis=1, keepdims=True)
    lim = 1.0 - 1e-12
    return np.where(n > lim, Y * (lim / n), Y)


def unit(rng, k, d):
    v = rng.normal(size=(k, d))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def radius_of(Y: np.ndarray) -> np.ndarray:
    return 2.0 * np.arctanh(np.minimum(np.linalg.norm(Y, axis=1), 1.0 - 1e-16))


# ------------------------------------------------------------------- step 0


def step0(net: Net, gname: str, cfg: dict, rng) -> dict:
    c0 = cfg["step0"]
    n_pts, n_st = c0["n_points"], c0["n_starts"]
    half = n_pts // 2
    # anchored: a random device moved a log-uniform distance in a random direction
    anc = rng.integers(net.n, size=half)
    s = np.exp(rng.uniform(math.log(0.01), math.log(c0["anchored_max_dist"]), (half, 1)))
    Ya = clamp(mobius_add(net.X[anc], unit(rng, half, 3) * np.tanh(s / 2)))
    # radial: uniform direction, radius uniform up to the embedding's max radius + 2 (7a)
    r = rng.uniform(0, net.max_radius + c0["radial_extra"], (n_pts - half, 1))
    Yr = clamp(unit(rng, n_pts - half, 3) * np.tanh(r / 2))
    # boundary stress sample: tree-edge bisectors (7b sampler), not the go/no-go
    nbrs, _ = tree_of(net.adj)
    emb = Emb(net.coords, nbrs)
    vs = rng.integers(net.n, size=c0["n_boundary"] // 4)
    with np.errstate(divide="ignore", invalid="ignore"):
        Yb = np.concatenate([sample_bisector(emb, int(v), rng, 4) for v in vs])
    finite = np.isfinite(Yb).all(1)
    nan_dropped = int((~finite).sum())  # 7b sampler: edges whose ends coincide at the clamp
    Yb = Yb[finite]
    Yb = Yb[rng.permutation(len(Yb))[: c0["n_boundary"]]]

    # sanity: batched router == Net.next_hop walk
    chk = rng.integers(len(Ya), size=100)
    Ychk = np.concatenate([Ya[chk], Yr[chk]])
    st = rng.integers(net.n, size=len(Ychk))
    got, _, _ = route(net, Ychk, st)
    ref = np.array([route_reference(net, y, int(s0)) for y, s0 in zip(Ychk, st, strict=True)])
    assert (got == ref).all(), "batched router disagrees with Net.next_hop"

    rows, summary = [], {}
    for name, Y in (("anchored", Ya), ("radial", Yr), ("boundary", Yb)):
        P = len(Y)
        starts = rng.integers(net.n, size=(P, n_st))
        stops, hops, ties = route(net, np.repeat(Y, n_st, 0), starts.ravel())
        stops = stops.reshape(P, n_st)
        consistent = (stops == stops[:, :1]).all(1)
        owner, _, d1, d2 = nearest2(net, Y)
        margin = d2 - d1
        at_owner = (stops == owner[:, None]).all(1)
        rows.append(pd.DataFrame({"graph": gname, "sample": name, "margin": margin,
                                  "consistent": consistent, "all_at_owner": at_owner,
                                  "radius": radius_of(Y)}))
        summary[name] = {
            "points": P,
            "consistent": float(consistent.mean()),
            "inconsistent_count": int((~consistent).sum()),
            "all_stops_at_voronoi_owner": float(at_owner.mean()),
            "mean_hops": float(hops.mean()),
            "near_edge_points": int((1 - np.linalg.norm(Y, axis=1) < EDGE_EPS).sum()),
            "margin_p01": float(np.quantile(margin, 0.01)),
            "margin_min": float(margin.min()),
            **ties,
        }
    df = pd.concat(rows)
    df["bin"] = pd.cut(df["margin"], STEP0_BINS, right=False)
    by_bin = (df.groupby(["sample", "bin"], observed=True)
                .agg(points=("consistent", "size"),
                     inconsistent=("consistent", lambda x: float(1 - x.mean())),
                     not_at_owner=("all_at_owner", lambda x: float(1 - x.mean())))
                .reset_index())
    by_bin["graph"] = gname
    rnd = df[df["sample"] != "boundary"]
    summary["random_10k"] = {"consistent": float(rnd["consistent"].mean()),
                             "inconsistent_count": int((~rnd["consistent"]).sum())}
    summary["boundary"]["nan_points_dropped"] = nan_dropped
    summary["go"] = bool(1 - rnd["consistent"].mean() <= c0["max_inconsistent"])
    return {"summary": summary, "by_bin": by_bin}


# -------------------------------------------------------------- data + model


class Mixture:
    """Depth-3 hierarchical Gaussian mixture in R^dim."""

    def __init__(self, cfg: dict, rng):
        d, b, sc = cfg["dim"], cfg["branching"], cfg["level_scales"]
        self.cfg, self.rng = cfg, rng
        l1 = rng.normal(0, sc[0], (b, d))
        l2 = (l1[:, None, :] + rng.normal(0, sc[1], (b, b, d))).reshape(-1, d)
        self.l2 = l2
        self.parent = np.repeat(np.arange(len(l2)), b)
        self.means = l2[self.parent] + rng.normal(0, sc[2], (len(self.parent), d))

    def add_leaves(self, k: int) -> np.ndarray:
        par = self.rng.integers(len(self.l2), size=k)
        new = self.l2[par] + self.rng.normal(0, self.cfg["level_scales"][2], (k, self.cfg["dim"]))
        self.means = np.concatenate([self.means, new])
        return np.arange(len(self.means) - k, len(self.means))

    def sample(self, leaves: np.ndarray, per: int, means: np.ndarray | None = None):
        m = self.means if means is None else means
        lab = np.repeat(leaves, per)
        x = m[lab] + self.rng.normal(0, self.cfg["noise"], (len(lab), self.cfg["dim"]))
        return x, lab


class MLP(torch.nn.Module):
    """f_theta: R^64 -> T_0 H^3; to_ball() maps the output onto the Poincare ball."""

    def __init__(self, d_in: int, hidden: list[int], init_out: float):
        super().__init__()
        layers, prev = [], d_in
        for h in hidden:
            layers += [torch.nn.Linear(prev, h), torch.nn.Tanh()]
            prev = h
        last = torch.nn.Linear(prev, 3)
        with torch.no_grad():
            last.weight.mul_(init_out)
            last.bias.zero_()
        self.net = torch.nn.Sequential(*layers, last)

    def forward(self, x):
        return self.net(x)


def to_ball(v: torch.Tensor):
    """exp_0 in the Poincare ball: y = tanh|v| v/|v| (hyperbolic radius 2|v|), and
    den_y = 1 - |y|^2 = sech^2|v| computed without cancellation."""
    nv = v.norm(dim=-1, keepdim=True).clamp_min(1e-300)
    y = torch.tanh(nv) / nv * v
    den = 1.0 / torch.cosh(nv.squeeze(-1)) ** 2
    return y, den


def hdist(y, den_y, t, den_t):
    z = ((y - t) ** 2).sum(-1) / (den_y * den_t)
    return 2.0 * torch.asinh(torch.sqrt(z + 1e-30))


def lr_at(step, total, lr0, lr1):
    return lr1 + 0.5 * (lr0 - lr1) * (1 + math.cos(math.pi * step / total))


def addresses(model, x: np.ndarray):
    with torch.no_grad():
        v = model(torch.from_numpy(x))
        y, den = to_ball(v)
    return y.numpy(), den.numpy()


def train(model, steps, lr0, lr1, batch, xs, ts, dts, rng, replay=None, stats=None):
    """Adam on mean hyperbolic distance to targets, plus an optional replay term.

    replay = dict(x, kind in {"dist","hinge"}, lam, y_pre/den_pre or owner, m,
                  Xall, den_all). stats collects NaNs and hinge activity."""
    opt = torch.optim.Adam(model.parameters(), lr=lr0)
    X, T, DT = torch.from_numpy(xs), torch.from_numpy(ts), torch.from_numpy(dts)
    n = len(xs)
    if replay is not None:
        R = torch.from_numpy(replay["x"])
        nr = len(R)
        active_ever = np.zeros(nr, dtype=bool)
        active_sum = 0.0
    nan_steps = 0
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps, lr0, lr1)
        idx = torch.from_numpy(rng.integers(n, size=batch))
        y, den = to_ball(model(X[idx]))
        loss = hdist(y, den, T[idx], DT[idx]).mean()
        if replay is not None:
            ridx_np = rng.integers(nr, size=min(batch // 2, nr))
            ridx = torch.from_numpy(ridx_np)
            yr, denr = to_ball(model(R[ridx]))
            if replay["kind"] == "dist":
                a = hdist(yr, denr, replay["y_pre"][ridx], replay["den_pre"][ridx])
                act = torch.ones_like(a, dtype=torch.bool)
                anchor = a.mean()
            else:
                own = replay["owner"][ridx]
                Xa, Da = replay["Xall"], replay["den_all"]
                with torch.no_grad():  # nearest competitor over all devices
                    k_all = ((yr[:, None, :] - Xa[None]) ** 2).sum(-1) / Da[None]
                    k_all.scatter_(1, own[:, None], float("inf"))
                    comp = k_all.argmin(1)
                d_own = hdist(yr, denr, Xa[own], Da[own])
                d_comp = hdist(yr, denr, Xa[comp], Da[comp])
                s = d_own - d_comp  # < 0 inside the owner's region
                h = torch.relu(s + replay["m"])
                act = h > 0
                anchor = h.mean()
            loss = loss + replay["lam"] * anchor
            a_np = act.numpy()
            active_ever[ridx_np[a_np]] = True
            active_sum += float(a_np.mean())
        if not torch.isfinite(loss):
            nan_steps += 1
            continue
        opt.zero_grad()
        loss.backward()
        opt.step()
    if stats is not None:
        stats["nan_steps"] = nan_steps
        if replay is not None:
            stats["active_frac_mean"] = active_sum / steps
            stats["active_ever"] = float(active_ever.mean())
    return model


# --------------------------------------------------------------- evaluation


def eval_addresses(net, model, x, rng):
    """Addresses of inputs x, their greedy stop (random start), owner/margin."""
    y, den = addresses(model, x)
    stop, hops, ties = route(net, y, rng.integers(net.n, size=len(y)))
    owner, runner, d1, d2 = nearest2(net, y, den)
    num = {
        "nan": int(np.isnan(y).sum()),
        "near_edge": int((1 - np.linalg.norm(y, axis=1) < EDGE_EPS).sum()),
        "max_radius": float(radius_of(y).max()),
        "stop_ne_owner": int((stop != owner).sum()),
        **ties,
    }
    return {"y": y, "den": den, "stop": stop, "owner": owner, "margin": d2 - d1,
            "hops": hops, "num": num}


def signed_margin(net, y, den, owner):
    """d(nearest competitor != owner) - d(owner): < 0 means y left owner's region."""
    K = keys_all(net, y)
    k_own = K[np.arange(len(y)), owner]
    K[np.arange(len(y)), owner] = np.inf
    return key_to_dist(K.min(1), den) - key_to_dist(k_own, den)


def hdist_np(y1, den1, y2, den2):
    z = ((y1 - y2) ** 2).sum(1) / (den1 * den2)
    return 2.0 * np.arcsinh(np.sqrt(z))


# --------------------------------------------------------------------- main


def run_graph(gname: str, cfg: dict, seed: int) -> dict:
    t0 = time.perf_counter()
    net = Net(GRAPHS[gname](N_DEV, GRAPH_SEED))
    rng = np.random.default_rng([seed, list(GRAPHS).index(gname)])
    torch.manual_seed(seed)
    res: dict = {"graph": gname, "devices": net.n, "max_radius": net.max_radius}
    print(f"\n=== {gname}: {net.n} devices, max radius {net.max_radius:.1f} "
          f"({time.perf_counter() - t0:.1f}s) ===")

    # ---- step 0
    s0 = step0(net, gname, cfg, rng)
    res["step0"] = s0["summary"]
    print(json.dumps(s0["summary"], indent=1), flush=True)
    if not s0["summary"]["go"]:
        print(f"  NO-GO on {gname}: regions not well defined; Steps 1-2 skipped")
        return {"res": res, "by_bin0": s0["by_bin"], "flips": None, "sleep": None}
    print(f"  step 0 done ({time.perf_counter() - t0:.1f}s)")

    # ---- step 1: contract + encoder
    dc, mc, sc = cfg["data"], cfg["model"], cfg["sleep"]
    mix = Mixture(dc, rng)
    n_old = len(mix.means)
    cap = cfg["contract"]["target_max_radius"][gname]
    r_dev = radius_of(net.X)
    pool = np.nonzero(r_dev <= cap)[0]
    tgt_dev = rng.choice(pool, size=n_old + sc["n_new"], replace=False)
    T_all, DT_all = net.X[tgt_dev], net.den[tgt_dev]
    res["target_radius"] = {"median": float(np.median(r_dev[tgt_dev])),
                            "max": float(r_dev[tgt_dev].max())}

    old = np.arange(n_old)
    x_tr, l_tr = mix.sample(old, dc["train_per_cluster"])
    x_te, l_te = mix.sample(old, dc["test_per_cluster"])
    model = MLP(dc["dim"], mc["hidden"], mc["init_out_scale"]).double()
    st1: dict = {}
    t1 = time.perf_counter()
    train(model, mc["pre_steps"], mc["lr"], mc["lr_final"], mc["batch"], x_tr,
          T_all[l_tr], DT_all[l_tr], rng, stats=st1)
    ev_te = eval_addresses(net, model, x_te, rng)
    ev_tr = eval_addresses(net, model, x_tr, rng)
    err = hdist_np(ev_te["y"], ev_te["den"], T_all[l_te], DT_all[l_te])
    res["step1"] = {
        "train_acc": float((ev_tr["stop"] == tgt_dev[l_tr]).mean()),
        "test_acc": float((ev_te["stop"] == tgt_dev[l_te]).mean()),
        "test_err_median": float(np.median(err)),
        "test_err_p90": float(np.quantile(err, 0.9)),
        "test_margin_median": float(np.median(ev_te["margin"])),
        "seconds": time.perf_counter() - t1,
        "numerics": {**ev_te["num"], **st1},
    }
    print("  step 1:", json.dumps(res["step1"]), flush=True)

    # replay buffer: pre-shift old inputs with their pre-sleep addresses and stops
    x_rb, l_rb = mix.sample(old, sc["replay_per_cluster"])
    ev_rb = eval_addresses(net, model, x_rb, rng)
    held = ev_te  # held-out pre-shift old inputs (not in the buffer)
    pre_state = copy.deepcopy(model.state_dict())

    sleep_rows, flip_rows = [], []
    new = mix.add_leaves(sc["n_new"])
    base_means = mix.means.copy()
    shift_dir = np.random.default_rng([seed, 7]).normal(
        0, dc["level_scales"][2], (n_old, dc["dim"]))
    for shift in sc["old_shift"]:
        means = base_means.copy()
        means[old] += shift * shift_dir
        allc = np.concatenate([old, new])
        x_s, l_s = mix.sample(allc, dc["train_per_cluster"], means)
        x_new_te, l_new_te = mix.sample(new, dc["test_per_cluster"], means)
        x_old_te, l_old_te = mix.sample(old, dc["test_per_cluster"], means)

        conds = [("A", None, None), ("B", "dist", None)]
        conds += [("C", "hinge", m) for m in sc["margins"]]
        for cname, kind, m in conds:
            model.load_state_dict(pre_state)
            trng = np.random.default_rng([seed, 11, int(shift * 1000)])
            torch.manual_seed(seed + 11)
            replay = None
            if kind == "dist":
                replay = {"x": x_rb, "kind": "dist", "lam": sc["lam"],
                          "y_pre": torch.from_numpy(ev_rb["y"]),
                          "den_pre": torch.from_numpy(ev_rb["den"])}
            elif kind == "hinge":
                replay = {"x": x_rb, "kind": "hinge", "lam": sc["lam"], "m": m,
                          "owner": torch.from_numpy(ev_rb["stop"]),
                          "Xall": torch.from_numpy(net.X), "den_all": torch.from_numpy(net.den)}
            st: dict = {}
            t2 = time.perf_counter()
            train(model, sc["steps"], sc["lr"], mc["lr_final"], mc["batch"], x_s,
                  T_all[l_s], DT_all[l_s], trng, replay=replay, stats=st)
            secs = time.perf_counter() - t2
            ev_rb2 = eval_addresses(net, model, x_rb, rng)
            ev_h2 = eval_addresses(net, model, x_te, rng)
            ev_new = eval_addresses(net, model, x_new_te, rng)
            ev_old = eval_addresses(net, model, x_old_te, rng)
            flip = ev_rb2["stop"] != ev_rb["stop"]
            flip_h = ev_h2["stop"] != held["stop"]
            drift = hdist_np(ev_rb["y"], ev_rb["den"], ev_rb2["y"], ev_rb2["den"])
            sm = signed_margin(net, ev_rb2["y"], ev_rb2["den"], ev_rb["stop"])
            label = cname if m is None else f"C m={m:g}"
            evs = (ev_rb2, ev_h2, ev_new, ev_old)
            row = {
                "graph": gname, "seed": seed, "shift": shift, "condition": label,
                "margin_m": m, "flip_replay": float(flip.mean()),
                "flip_heldout": float(flip_h.mean()),
                "drift_mean": float(drift.mean()), "drift_median": float(np.median(drift)),
                "new_acc": float((ev_new["stop"] == tgt_dev[l_new_te]).mean()),
                "shifted_old_acc": float((ev_old["stop"] == tgt_dev[l_old_te]).mean()),
                "replay_inside_frac": float((sm > 0).mean()),
                "constrained_frac_per_step": st.get("active_frac_mean",
                                                    1.0 if kind == "dist" else 0.0),
                "constrained_ever": st.get("active_ever", 1.0 if kind == "dist" else 0.0),
                "nan_steps": st["nan_steps"],
                "near_edge_outputs": sum(e["num"]["near_edge"] for e in evs),
                "nan_outputs": sum(e["num"]["nan"] for e in evs),
                "route_stop_ties": sum(e["num"]["stop_ties"] for e in evs),
                "route_choice_ties": sum(e["num"]["choice_ties"] for e in evs),
                "stop_ne_voronoi": sum(e["num"]["stop_ne_owner"] for e in evs),
                "max_out_radius": max(e["num"]["max_radius"] for e in evs),
                "seconds": secs,
            }
            sleep_rows.append(row)
            for setname, mpre, fl in (("replay", ev_rb["margin"], flip),
                                      ("heldout", held["margin"], flip_h)):
                flip_rows.append(pd.DataFrame({"graph": gname, "seed": seed, "shift": shift,
                                               "condition": label, "set": setname,
                                               "pre_margin": mpre, "flip": fl}))
            print(f"  shift {shift:g} {label:9s} flip {row['flip_replay']:.4f} "
                  f"(held {row['flip_heldout']:.4f}) drift {row['drift_mean']:.3f} "
                  f"new {row['new_acc']:.3f} old' {row['shifted_old_acc']:.3f} "
                  f"constr {row['constrained_frac_per_step']:.3f}/{row['constrained_ever']:.3f} "
                  f"({secs:.1f}s)", flush=True)
    res["seconds"] = time.perf_counter() - t0
    return {"res": res, "by_bin0": s0["by_bin"], "flips": pd.concat(flip_rows),
            "sleep": pd.DataFrame(sleep_rows)}


# --------------------------------------------------------------------- plot

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # dataviz reference slots 1-4
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def plot_flips(fl: pd.DataFrame, sleep: pd.DataFrame, path: Path) -> None:
    """Flip rate vs pre-sleep margin, one panel per graph; A, B and C at the
    margin m with the lowest replay flip rate (ties -> fewest constrained)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    graphs = list(dict.fromkeys(fl["graph"]))
    shifts = sorted(sleep["shift"].unique())
    fig, axes = plt.subplots(len(shifts), len(graphs), figsize=(5.4 * len(graphs),
                             3.4 * len(shifts)), squeeze=False, sharey=True)
    labels = [f"[{a:g}, {b:g})" for a, b in zip(MARGIN_BINS[:-1], MARGIN_BINS[1:], strict=True)]
    for ax, (shift, g) in zip(axes.ravel(), [(a, b) for a in shifts for b in graphs],
                              strict=True):
        sg = sleep[(sleep.graph == g) & (sleep["shift"] == shift)]
        cs = sg[sg.condition.str.startswith("C")].groupby("condition")[
            ["flip_replay", "constrained_frac_per_step"]].mean().sort_values(
            ["flip_replay", "constrained_frac_per_step"])
        conds = ["A", "B", cs.index[0]]
        d = fl[(fl.graph == g) & (fl["shift"] == shift) & (fl.set == "replay")].copy()
        d = d[d.condition.isin(conds)]
        d["bin"] = pd.cut(d.pre_margin, MARGIN_BINS, right=False, labels=labels)
        for i, c in enumerate(conds):
            r = d[d.condition == c].groupby("bin", observed=False)["flip"].mean() * 100
            ax.plot(range(len(labels)), r.values, color=SERIES[i], lw=2, marker="o", ms=6,
                    mec="white", mew=1.5, label={"A": "A  no anchor", "B": "B  distance anchor"}
                    .get(c, f"C  region hinge, {c[2:]}"))
        n = d[d.condition == "A"].groupby("bin", observed=False).size()
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels([f"{lab}\nn={k}" for lab, k in zip(labels, n.values, strict=True)],
                           fontsize=7.5, color=INK2)
        ax.set_title(f"{g}1k, old-mean shift {shift:g}", fontsize=10, color=INK, loc="left")
        ax.set_xlabel("pre-sleep margin d(2nd) - d(owner), hyperbolic", fontsize=8.5, color=INK2)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=8)
        ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    for row in axes:
        row[0].set_ylabel("route-flip rate, replayed old inputs (%)", fontsize=8.5, color=INK2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "config.toml"))
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--graphs", default=None, help="comma list, overrides config")
    ap.add_argument("--lam", type=float, default=None, help="override sleep.lam")
    ap.add_argument("--tag", default="", help="suffix for output file names")
    args = ap.parse_args()
    cfg = tomllib.loads(Path(args.config).read_text())
    seed = cfg["seed"] if args.seed is None else args.seed
    graphs = cfg["graphs"] if args.graphs is None else args.graphs.split(",")
    if args.lam is not None:
        cfg["sleep"]["lam"] = args.lam
    torch.set_num_threads(cfg["torch_threads"])
    torch.use_deterministic_algorithms(True)
    OUT.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    outs = [run_graph(g, cfg, seed) for g in graphs]
    tag = f"seed{seed}{args.tag}"
    pd.concat([o["by_bin0"] for o in outs]).to_csv(OUT / f"step0_bins_{tag}.csv", index=False)
    sl = [o["sleep"] for o in outs if o["sleep"] is not None]
    if sl:
        pd.concat(sl).to_csv(OUT / f"sleep_{tag}.csv", index=False)
        fl = pd.concat([o["flips"] for o in outs if o["flips"] is not None])
        fl.to_csv(OUT / f"flips_{tag}.csv.gz", index=False)
        plot_flips(fl, pd.concat(sl), HERE / f"flip_vs_margin_{tag}.png")
    summary = {"seed": seed, "config": cfg, "graphs": [o["res"] for o in outs],
               "total_seconds": time.perf_counter() - t0}
    (OUT / f"summary_{tag}.json").write_text(json.dumps(summary, indent=1, default=float))
    print(f"\ntotal {summary['total_seconds']:.0f}s")


if __name__ == "__main__":
    main()
