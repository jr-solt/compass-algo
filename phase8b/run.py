"""Phase 8b: closing the protection gap of the region anchor.

Phase 8a found that the region hinge (C) keeps *replayed* old inputs on their
devices but lets similar *held-out* old inputs cross region boundaries (up to ~6%
flips vs <= 2.5% for the distance anchor B). New conditions:
  C+noise  hinge on the buffer and on jittered copies x + eps, eps ~ N(0, (sigma*s)^2),
           s = within-leaf std; sigma in {0.1, 0.25, 0.5}
  C+B      hinge + lambda x B's distance term; lambda in {0.01, 0.1, 0.3}
  C+noise+B  the best sigma with the best lambda (stage 2, chosen from stage 1)
plus A, B, C (m = 0.1) and C m = 0.5 / 1 as baselines; 8 seeds.

Everything before the sleep is Phase 8a's own code and random stream, run unchanged
(including its Step 0, which only advances the stream), so the pre-sleep encoder,
replay buffer and held-out set for seeds 0-2 are exactly 8a's. Sleep data and
routing starts use per-shift generators, so conditions don't perturb each other.

Run:     uv run python phase8b/run.py --seed N [--stage 1|2]
Outputs: phase8b/out/sleep_seed{N}_stage{K}.csv, pre_seed{N}.json
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import time
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("phase8a_run", HERE.parent / "phase8a" / "run.py")
p8a = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p8a)

OUT = HERE / "out"


def train_sleep(model, steps, lr0, lr1, batch, xs, ts, dts, rng, nrng, rep, cond, leaf_std):
    """8a's sleep loop with a combined anchor:
    loss = task + hinge_w * mean hinge(clean [+ jittered]) + dist_w * mean d(f(x_r), y_pre).
    Minibatch indices come from `rng` exactly as in 8a; jitter from `nrng`."""
    opt = torch.optim.Adam(model.parameters(), lr=lr0)
    X, T, DT = torch.from_numpy(xs), torch.from_numpy(ts), torch.from_numpy(dts)
    R = torch.from_numpy(rep["x"])
    nr = len(R)
    use_h, use_d = cond["hinge"] > 0, cond["dist"] > 0
    sig = cond["sigma"] * leaf_std
    active_ever = np.zeros(nr, dtype=bool)
    active_sum = jit_active_sum = 0.0
    nan_steps = 0
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = p8a.lr_at(step, steps, lr0, lr1)
        idx = torch.from_numpy(rng.integers(len(xs), size=batch))
        y, den = p8a.to_ball(model(X[idx]))
        loss = p8a.hdist(y, den, T[idx], DT[idx]).mean()
        if use_h or use_d:
            ridx_np = rng.integers(nr, size=min(batch // 2, nr))
            ridx = torch.from_numpy(ridx_np)
            xr = R[ridx]
            yr, denr = p8a.to_ball(model(xr))
            if use_d:
                loss = loss + cond["dist"] * p8a.hdist(
                    yr, denr, rep["y_pre"][ridx], rep["den_pre"][ridx]).mean()
            if use_h:
                own = rep["owner"][ridx]
                h = hinge(yr, denr, own, rep, cond["m"])
                act = (h > 0).numpy()
                active_ever[ridx_np[act]] = True
                active_sum += float(act.mean())
                if sig > 0:
                    xj = xr + sig * torch.from_numpy(nrng.normal(size=tuple(xr.shape)))
                    yj, denj = p8a.to_ball(model(xj))
                    hj = hinge(yj, denj, own, rep, cond["m"])
                    jit_active_sum += float((hj > 0).numpy().mean())
                    h = torch.cat([h, hj])
                loss = loss + cond["hinge"] * h.mean()
        if not torch.isfinite(loss):
            nan_steps += 1
            continue
        opt.zero_grad()
        loss.backward()
        opt.step()
    return {"nan_steps": nan_steps,
            "constrained_frac_per_step": (active_sum / steps if use_h else float(use_d)),
            "constrained_ever": (float(active_ever.mean()) if use_h else float(use_d)),
            "jitter_active_per_step": jit_active_sum / steps if sig > 0 else 0.0}


def hinge(y, den, own, rep, m):
    """relu(d(owner) - d(nearest other device) + m): 8a's region hinge."""
    Xa, Da = rep["Xall"], rep["den_all"]
    with torch.no_grad():
        k_all = ((y[:, None, :] - Xa[None]) ** 2).sum(-1) / Da[None]
        k_all.scatter_(1, own[:, None], float("inf"))
        comp = k_all.argmin(1)
    s = p8a.hdist(y, den, Xa[own], Da[own]) - p8a.hdist(y, den, Xa[comp], Da[comp])
    return torch.relu(s + m)


def conditions(cfg: dict, stage: int) -> dict:
    if stage == 1:
        out = {k: dict(v) for k, v in cfg["conditions"].items()}
    else:
        cb = cfg["combo"]
        if "unset" in (cb["sigma"], cb["dist"]):
            raise SystemExit("set [combo] sigma and dist in config.toml before stage 2")
        sigmas = cb["sigma"] if isinstance(cb["sigma"], list) else [cb["sigma"]]
        out = {f"C+noise+B s={sg:g} l={cb['dist']:g}":
               {"m": cfg["base"]["margin"], "hinge": cfg["base"]["lam"],
                "dist": cb["dist"], "sigma": sg} for sg in sigmas}
    for v in out.values():
        if v["m"] == "none":
            v["m"] = None
    return out


def run_graph(gname: str, cfg: dict, cfg8a: dict, seed: int, stage: int):
    t0 = time.perf_counter()
    gi = list(p8a.GRAPHS).index(gname)
    net = p8a.Net(p8a.GRAPHS[gname](p8a.N_DEV, p8a.GRAPH_SEED))
    rng = np.random.default_rng([seed, gi])
    torch.manual_seed(seed)

    # ---- 8a's pre-sleep pipeline, call for call (Step 0 only advances the stream)
    p8a.step0(net, gname, cfg8a, rng)
    dc, mc, sc = cfg8a["data"], cfg8a["model"], cfg8a["sleep"]
    mix = p8a.Mixture(dc, rng)
    n_old = len(mix.means)
    r_dev = p8a.radius_of(net.X)
    pool = np.nonzero(r_dev <= cfg8a["contract"]["target_max_radius"][gname])[0]
    tgt_dev = rng.choice(pool, size=n_old + sc["n_new"], replace=False)
    T_all, DT_all = net.X[tgt_dev], net.den[tgt_dev]
    old = np.arange(n_old)
    x_tr, l_tr = mix.sample(old, dc["train_per_cluster"])
    x_te, l_te = mix.sample(old, dc["test_per_cluster"])
    model = p8a.MLP(dc["dim"], mc["hidden"], mc["init_out_scale"]).double()
    p8a.train(model, mc["pre_steps"], mc["lr"], mc["lr_final"], mc["batch"], x_tr,
              T_all[l_tr], DT_all[l_tr], rng)
    ev_te = p8a.eval_addresses(net, model, x_te, rng)
    p8a.eval_addresses(net, model, x_tr, rng)  # 8a evaluates train here; keep the stream
    x_rb, l_rb = mix.sample(old, sc["replay_per_cluster"])
    ev_rb = p8a.eval_addresses(net, model, x_rb, rng)
    pre_state = copy.deepcopy(model.state_dict())
    new = mix.add_leaves(sc["n_new"])
    base_means = mix.means.copy()
    shift_dir = np.random.default_rng([seed, 7]).normal(
        0, dc["level_scales"][2], (n_old, dc["dim"]))
    pre = {"graph": gname, "seed": seed,
           "test_acc": float((ev_te["stop"] == tgt_dev[l_te]).mean()),
           "replay_acc": float((ev_rb["stop"] == tgt_dev[l_rb]).mean()),
           "heldout_margin_median": float(np.median(ev_te["margin"])),
           "seconds": time.perf_counter() - t0}
    print(f"=== {gname} seed {seed}: pre-sleep test acc {pre['test_acc']:.4f} "
          f"({pre['seconds']:.0f}s)", flush=True)

    rep = {"x": x_rb, "owner": torch.from_numpy(ev_rb["stop"]),
           "y_pre": torch.from_numpy(ev_rb["y"]), "den_pre": torch.from_numpy(ev_rb["den"]),
           "Xall": torch.from_numpy(net.X), "den_all": torch.from_numpy(net.den)}
    rows = []
    for shift in cfg["shifts"]:
        sk = int(round(shift * 1000))
        means = base_means.copy()
        means[old] += shift * shift_dir
        mix.rng = np.random.default_rng([seed, gi, 13, sk])  # sleep data stream
        x_s, l_s = mix.sample(np.concatenate([old, new]), dc["train_per_cluster"], means)
        x_new_te, l_new_te = mix.sample(new, dc["test_per_cluster"], means)
        for cname, cond in conditions(cfg, stage).items():
            model.load_state_dict(pre_state)
            torch.manual_seed(seed + 11)
            t2 = time.perf_counter()
            st = train_sleep(model, sc["steps"], sc["lr"], mc["lr_final"], mc["batch"], x_s,
                             T_all[l_s], DT_all[l_s], np.random.default_rng([seed, 11, sk]),
                             np.random.default_rng([seed, 17, sk]), rep, cond,
                             cfg["base"]["leaf_std"])
            secs = time.perf_counter() - t2
            erng = np.random.default_rng([seed, gi, 19, sk])
            ev_rb2 = p8a.eval_addresses(net, model, x_rb, erng)
            ev_h2 = p8a.eval_addresses(net, model, x_te, erng)
            ev_new = p8a.eval_addresses(net, model, x_new_te, erng)
            evs = (ev_rb2, ev_h2, ev_new)
            row = {
                "graph": gname, "seed": seed, "shift": shift, "condition": cname, **{
                    f"cond_{k}": v for k, v in cond.items()},
                "flip_replay": float((ev_rb2["stop"] != ev_rb["stop"]).mean()),
                "flip_heldout": float((ev_h2["stop"] != ev_te["stop"]).mean()),
                "drift_replay": float(p8a.hdist_np(ev_rb["y"], ev_rb["den"],
                                                   ev_rb2["y"], ev_rb2["den"]).mean()),
                "drift_heldout": float(p8a.hdist_np(ev_te["y"], ev_te["den"],
                                                    ev_h2["y"], ev_h2["den"]).mean()),
                "new_acc": float((ev_new["stop"] == tgt_dev[l_new_te]).mean()),
                **st,
                "nan_outputs": sum(e["num"]["nan"] for e in evs),
                "near_edge_outputs": sum(e["num"]["near_edge"] for e in evs),
                "route_ties": sum(e["num"]["stop_ties"] + e["num"]["choice_ties"] for e in evs),
                "stop_ne_voronoi": sum(e["num"]["stop_ne_owner"] for e in evs),
                "seconds": secs,
            }
            rows.append(row)
            print(f"  {gname} s{seed} shift {shift:g} {cname:16s} flip {row['flip_replay']:.4f}"
                  f" held {row['flip_heldout']:.4f} drift {row['drift_replay']:.3f} "
                  f"new {row['new_acc']:.3f} ({secs:.0f}s)", flush=True)
    return pre, rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "config.toml"))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--stage", type=int, default=1, choices=(1, 2))
    ap.add_argument("--graphs", default=None)
    args = ap.parse_args()
    cfg = tomllib.loads(Path(args.config).read_text())
    cfg8a = tomllib.loads((HERE.parent / "phase8a" / "config.toml").read_text())
    graphs = cfg["graphs"] if args.graphs is None else args.graphs.split(",")
    torch.set_num_threads(cfg["torch_threads"])
    torch.use_deterministic_algorithms(True)
    OUT.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    pres, rows = [], []
    for g in graphs:
        pre, r = run_graph(g, cfg, cfg8a, args.seed, args.stage)
        pres.append(pre)
        rows += r
    pd.DataFrame(rows).to_csv(OUT / f"sleep_seed{args.seed}_stage{args.stage}.csv", index=False)
    pj = OUT / f"pre_seed{args.seed}.json"
    meta = json.loads(pj.read_text()) if pj.exists() else {}  # keep other stages' timings
    meta.update({"seed": args.seed, "pre": pres,
                 f"seconds_stage{args.stage}": time.perf_counter() - t0})
    pj.write_text(json.dumps(meta, indent=1))
    print(f"total {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
