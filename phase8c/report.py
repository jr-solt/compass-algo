"""Phase 8c report: tables (mean ± 95% t-CI over seeds) and the reachability plot.

Run after phase8c/run.py for each seed:  uv run python phase8c/report.py
Writes out/tables.md and phase8c/reach_vs_depth.png.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
RAD_BINS = [0, 4, 7, 10, 14, 18, 22, 28]


def ci(x) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return (float(x.mean()) if len(x) else np.nan), np.nan
    return float(x.mean()), float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1)
                                  / np.sqrt(len(x)))


def fmt(m, h, scale=100.0, p=1):
    if not np.isfinite(m):
        return "-"
    if not np.isfinite(h):
        return f"{m * scale:.{p}f}"
    return f"{m * scale:.{p}f} ± {h * scale:.{p}f}"


def md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)]
    return "\n".join(out)


def load_csv(stem: str) -> pd.DataFrame:
    fs = sorted(OUT.glob(f"{stem}_seed*.csv*"))
    return pd.concat([pd.read_csv(f).assign(seed=int(f.name.split("seed")[1].split(".")[0]))
                      for f in fs]) if fs else pd.DataFrame()


def summaries() -> list[dict]:
    rows = []
    for f in sorted(OUT.glob("summary_seed*.json")):
        s = json.loads(f.read_text())
        for g in s["graphs"]:
            rows.append(g)
    return rows


def tab_step0(s0: pd.DataFrame) -> str:
    s0 = s0[s0.seed == s0.seed.min()].copy()  # the substrate does not depend on the seed
    s0["rbin"] = pd.cut(s0.r, RAD_BINS, right=False)
    lines = []
    for g, x in s0.groupby("graph", sort=False):
        ex = x[x.eps == 0]
        row = {"graph": g, "eps (rel. error on tangent vector)": "0 (exact float64)"}
        for b, y in ex.groupby("rbin", observed=True):
            row[f"r {b}"] = f"{100 * y.reached_all_starts.mean():.0f}"
        rows = [row]
        for e, y in x[x.eps > 0].groupby("eps"):
            r = {"graph": g, "eps (rel. error on tangent vector)": f"{e:g}"}
            for b, z in y.groupby("rbin", observed=True):
                r[f"r {b}"] = f"{100 * z.reached_frac.mean():.0f}"
            rows.append(r)
        lines.append(md(pd.DataFrame(rows).fillna("-")))
        cnt = ex.groupby("rbin", observed=True).size()
        lines.append("devices per bin: " + ", ".join(f"{b}: {c}" for b, c in cnt.items()))
    return "\n\n".join(lines)


def tab_encoders(S: list[dict]) -> str:
    df = pd.DataFrame([{"graph": s["graph"], "seed": s["seed"], **s["encoders"]} for s in S])
    rows = []
    for g, x in df.groupby("graph", sort=False):
        for enc in ("base", "chain"):
            rows.append({
                "graph": g, "encoder": {"base": "global address (8a, uncapped)",
                                        "chain": "waypoint chain"}[enc],
                "test acc %": fmt(*ci(x[f"{enc}_acc"])),
                "reachable % (acc ≥ 90%)": fmt(*ci(x[f"{enc}_reachable"])),
                "reachable % (acc ≥ 50%)": fmt(*ci(x[f"{enc}_reachable_50"])),
                "acc shallow (r ≤ 7) %": fmt(*ci(x[f"{enc}_acc_shallow"])),
                "acc deep (r > 7) %": fmt(*ci(x[f"{enc}_acc_deep"])),
                "deep − shallow (pts)": fmt(*ci(x[f"{enc}_acc_deep"] -
                                               x[f"{enc}_acc_shallow"])),
            })
    return md(pd.DataFrame(rows)) + f"\n\nseeds: {sorted(df.seed.unique().tolist())}"


def tab_oracle(S: list[dict], hops: pd.DataFrame) -> str:
    rows = []
    for g in dict.fromkeys(s["graph"] for s in S):
        s = next(x for x in S if x["graph"] == g)  # deterministic in the substrate
        o, c = s["oracle"], s["contract"]
        rows.append({
            "graph": g, "K": c["K"], "chain lengths (0..K)": c["chain_len_hist"],
            "reached %": f"{100 * o['reached']:.2f}",
            "hops chain / global greedy": f"{o['hops_chain_mean']:.2f} / "
                                          f"{o['hops_global_mean']:.2f}",
            "stretch vs shortest path (chain / global)":
                f"{o['stretch_chain_vs_sp']:.3f} / {o['stretch_global_vs_sp']:.3f}",
            "composition error max (p99)":
                f"{o['comp_err_max']:.1e} ({o['comp_err_p99']:.1e})",
            "Lorentz norm rel. dev. max": f"{o['lorentz_dev_max']:.1e}",
            "ties stop / choice": f"{o['orc_stop_ties']} / {o['orc_choice_ties']}",
        })
    t = md(pd.DataFrame(rows))
    h = hops[hops.seed == hops.seed.min()].copy()
    h = h[h.sp > 0]
    h["dbin"] = pd.cut(h.depth, [0, 2, 4, 6, 9, 12, 19], right=False)
    g2 = (h.groupby(["graph", "dbin"], sort=False, observed=True)
          .apply(lambda x: pd.Series({"routes": len(x),
                                      "chain stretch": round(x.chain.sum() / x.sp.sum(), 3),
                                      "global stretch": round(x.global_.sum() / x.sp.sum(),
                                                              3)}),
                 include_groups=False).reset_index()) if "global_" in h else None
    if g2 is None:
        h = h.rename(columns={"global": "global_"})
        g2 = (h.groupby(["graph", "dbin"], sort=False, observed=True)
              .apply(lambda x: pd.Series({
                  "routes": str(len(x)),
                  "chain stretch": round(x.chain.sum() / x.sp.sum(), 3),
                  "global greedy stretch": round(x.global_.sum() / x.sp.sum(), 3)}),
                  include_groups=False).reset_index())
    g2 = g2.sort_values(["graph", "dbin"])
    return t + "\n\nStretch by target tree depth:\n\n" + md(g2.rename(
        columns={"dbin": "target tree depth"}))


def tab_levels(lv: pd.DataFrame, prop: pd.DataFrame) -> str:
    rows = []
    for (g, k, kind), x in lv.sort_values(["graph", "level", "kind"],
                                          ascending=[True, True, False]).groupby(
            ["graph", "level", "kind"], sort=False):
        rows.append({"graph": g, "level": k, "kind": kind,
                     "inputs/seed": int(x.n.mean()),
                     "encoder error, true frame %": fmt(*ci(x.indep_err), 100, 2),
                     "error given previous levels right %": fmt(*ci(x.cond_err), 100, 2),
                     "wrong at this level (any cause) %": fmt(*ci(x.uncond_wrong), 100, 2)})
    t1 = md(pd.DataFrame(rows))
    rows = []
    for (g, k), x in prop.groupby(["graph", "first_wrong_level"]):
        rows.append({"graph": g, "first wrong level": k, "inputs/seed": f"{x.n.mean():.0f}",
                     "still delivered to t %": fmt(*ci(x.final_correct_anyway), 100, 1)})
    return t1 + "\n\nPropagation: once a level goes wrong, how often the packet still " \
                "ends at the target:\n\n" + md(pd.DataFrame(rows))


def tab_sleep(sl: pd.DataFrame, slv: pd.DataFrame) -> str:
    if sl.empty:
        return "(no sleep runs)"
    rows = []
    for (g, sh, c), x in sl.groupby(["graph", "shift", "condition"], sort=False):
        rows.append({"graph": g, "shift": sh, "condition": c, "seeds": len(x),
                     "e2e held-out flip %": fmt(*ci(x.e2e_flip_heldout), 100, 2),
                     "e2e replay flip %": fmt(*ci(x.e2e_flip_replay), 100, 2),
                     "new-task acc %": fmt(*ci(x.new_acc)),
                     "old held-out acc %": fmt(*ci(x.old_acc_heldout)),
                     "hinge active %": fmt(*ci(x.hinge_active_frac)),
                     "sec": f"{x.seconds.mean():.0f}"})
    t1 = md(pd.DataFrame(rows))
    rows = []
    order = {c: i for i, c in enumerate(dict.fromkeys(slv.condition))}
    sv = slv[slv.kind == "waypoint"].copy()
    sv["co"] = sv.condition.map(order)
    for (g, _co, k, _sh, c), x in sv.groupby(["graph", "co", "level", "shift", "condition"]):
        h, r = x[x.set == "heldout"], x[x.set == "replay"]
        rows.append({"graph": g, "condition": c, "level": k,
                     "held-out flip %": fmt(*ci(h.flip), 100, 2),
                     "replay flip %": fmt(*ci(r.flip), 100, 2),
                     "held-out drift": fmt(*ci(h.drift), 1, 3)})
    t2 = md(pd.DataFrame(rows))
    st = slv[slv.kind == "stop"].groupby(["graph", "condition", "set"], sort=False).flip
    t3 = md(st.agg(lambda f: fmt(*ci(f), 100, 2)).reset_index().rename(
        columns={"flip": "stop-token flip % (all padded levels)"}))
    return (t1 + "\n\nPer level (waypoint levels; flip = owner of a_k in the true frame "
            "w_{k-1} changed):\n\n" + t2 + "\n\nStop-token levels:\n\n" + t3)


def tab_margin(per_dev: pd.DataFrame) -> str:
    """Do failing targets have small cells? Exact-address margin per level, pooled."""
    x = per_dev.copy()
    x["min margin of exact chain"] = pd.cut(x.margin_min, [0, 0.1, 0.25, 0.5, 1, 2, np.inf],
                                            right=False).astype(str)
    g = x.groupby(["graph", "min margin of exact chain"], sort=True).agg(
        targets=("chain", "size"), chain_acc=("chain", "mean"),
        level1_wrong=("wrong_l1", "mean"), base_acc=("base", "mean")).reset_index()
    for c in ("chain_acc", "level1_wrong", "base_acc"):
        g[c] = (100 * g[c]).round(1)
    return md(g.rename(columns={"chain_acc": "chain acc %",
                                "level1_wrong": "level-1 wrong %",
                                "base_acc": "global-address acc %"}))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return np.nan, np.nan
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def plot(per_dev: pd.DataFrame, s0: pd.DataFrame, path: Path, thr: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    graphs = list(dict.fromkeys(per_dev.graph))
    fig, axes = plt.subplots(1, len(graphs), figsize=(5.8 * len(graphs), 4.3), squeeze=False)
    for ax, g in zip(axes[0], graphs, strict=True):
        x = per_dev[per_dev.graph == g].copy()
        x["rbin"] = pd.cut(x.r, RAD_BINS, right=False)
        bins = [b for b in x.rbin.cat.categories if (x.rbin == b).any()]
        pos = np.arange(len(bins))
        for j, (col, lab) in enumerate((("base", "global address (8a), uncapped"),
                                        ("chain", "waypoint chain"))):
            m, lo, hi = [], [], []
            for b in bins:
                y = x[x.rbin == b][col] >= thr
                m.append(y.mean())
                a_, b_ = wilson(int(y.sum()), len(y))
                lo.append(y.mean() - a_)
                hi.append(b_ - y.mean())
            ax.errorbar(pos, 100 * np.array(m), yerr=100 * np.clip(np.array([lo, hi]), 0, 1),
                        color=SERIES[j], marker="o", ms=6, lw=2, capsize=0, label=lab,
                        mec="white", mew=1.2, elinewidth=1.2)
        e = s0[(s0.graph == g) & (s0.eps == 0) & (s0.seed == s0.seed.min())].copy()
        e["rbin"] = pd.cut(e.r, RAD_BINS, right=False)
        ex = [e[e.rbin == b].reached_all_starts.mean() for b in bins]
        ax.plot(pos, 100 * np.array(ex), color=INK2, ls="--", lw=1.2,
                label="exact coordinates, no encoder (step 0)")
        ax.set_xticks(pos, [f"{b.left:g}–{b.right:g}\nn={int((x.rbin == b).sum())}"
                            for b in bins])
        ax.set_title(f"{g}1k", loc="left", fontsize=10, color=INK)
        ax.set_xlabel("target device radius (hyperbolic); n = targets over 8 seeds",
                      fontsize=8.5, color=INK2)
        ax.set_ylabel(f"targets reachable (≥ {thr:.0%} of inputs) %", fontsize=8.5,
                      color=INK2)
        ax.set_ylim(-3, 104)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=8)
    axes[0][0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.text(0.01, 0.01, "Bars: 95% Wilson interval over targets pooled across seeds. "
             "8a/8b's contract only allowed r ≤ 7.", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    S = summaries()
    s0, hops = load_csv("step0"), load_csv("hops")
    lv, prop, per_dev = load_csv("lv"), load_csv("prop"), load_csv("per_dev")
    sl, slv = load_csv("sleep"), load_csv("sleep_levels")
    thr = 0.9
    num = pd.DataFrame([{"graph": s["graph"], "seed": s["seed"],
                         "nan_steps": s["encoders"]["nan_steps"],
                         "nan_outputs": s["encoders"]["nan_outputs"],
                         "addr_radius_max": round(s["encoders"]["addr_radius_max"], 2),
                         **{f"route_check_{k}": v for k, v in s["route_check"].items()},
                         "seconds": round(s["seconds"])} for s in S])
    text = ["## Step 0: exact coordinates, no encoder (reach %, by device radius)\n",
            tab_step0(s0),
            "\n## Contract and oracle chain routing (exact addresses)\n", tab_oracle(S, hops),
            "\n## Encoders: global address vs waypoint chain\n", tab_encoders(S),
            "\n## Target cell margins vs accuracy (targets pooled over seeds)\n",
            tab_margin(per_dev),
            "\n## Per-level error and propagation (waypoint chain, held-out test inputs)\n",
            tab_levels(lv, prop),
            "\n## Sleep with chained addresses\n", tab_sleep(sl, slv),
            "\n## Numerics and routing check\n", md(num)]
    (OUT / "tables.md").write_text("\n".join(text) + "\n")
    plot(per_dev, s0, HERE / "reach_vs_depth.png", thr)
    print((OUT / "tables.md").read_text())


if __name__ == "__main__":
    main()
