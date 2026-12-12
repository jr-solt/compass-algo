"""Phase 8b report: means with 95% CIs over seeds, paired deltas, success check, plot.

uv run python phase8b/report.py   ->  phase8b/out/tables.md, phase8b/heldout_vs_drift.png
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]  # dataviz slots 1-5
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def ci(x: pd.Series) -> tuple[float, float]:
    """Mean and 95% t half-width over seeds."""
    x = x.dropna()
    n = len(x)
    if n < 2:
        return float(x.mean()), float("nan")
    return float(x.mean()), float(stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n))


def fmt(m: float, h: float, k: float = 100.0, nd: int = 2) -> str:
    return f"{k * m:.{nd}f} ± {k * h:.{nd}f}"


def load() -> pd.DataFrame:
    d = pd.concat(pd.read_csv(p) for p in sorted(OUT.glob("sleep_seed*_stage*.csv")))
    key = ["graph", "shift", "seed"]
    ref = {c: d[d.condition == c].set_index(key) for c in ("A", "B", "C")}
    d = d.set_index(key)
    d["d_new_vs_A"] = d.new_acc - ref["A"].new_acc.reindex(d.index).values
    d["d_held_vs_B"] = d.flip_heldout - ref["B"].flip_heldout.reindex(d.index).values
    d["drift_free"] = d.drift_replay / ref["C"].drift_replay.reindex(d.index).values
    return d.reset_index()


def family(c: str) -> int:
    """Plot colour slot: B 0, C (any m) 1, C+noise 2, C+B 3, C+noise+B 4."""
    head = c.split(" ", 1)[0]
    return {"B": 0, "C": 1, "C+noise": 2, "C+B": 3, "C+noise+B": 4}[head]


def summarize(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (g, sh, c), x in d.groupby(["graph", "shift", "condition"], sort=False):
        r = {"graph": g, "shift": sh, "condition": c, "n": len(x)}
        for col in ("flip_replay", "flip_heldout", "drift_replay", "drift_free", "new_acc",
                    "d_new_vs_A", "d_held_vs_B", "constrained_frac_per_step"):
            r[col], r[col + "_ci"] = ci(x[col])
        # success: held-out <= B (mean), >= half of C's drift, new-task within 3 of A
        r["ok_heldout"] = r["flip_heldout"] <= d[(d.graph == g) & (d["shift"] == sh) &
                                                  (d.condition == "B")].flip_heldout.mean()
        r["ok_drift"] = r["drift_free"] >= 0.5
        r["ok_new"] = r["d_new_vs_A"] >= -0.03                    # mean within 3 points
        r["ok_new_strict"] = r["d_new_vs_A"] - r["d_new_vs_A_ci"] >= -0.03  # whole CI
        # "CIs not overlapping worse": fail only if the whole CI lies below -3 points
        r["ok_new_ci"] = r["d_new_vs_A"] + r["d_new_vs_A_ci"] >= -0.03
        r["success"] = r["ok_heldout"] and r["ok_drift"] and r["ok_new"]
        r["success_ci"] = r["ok_heldout"] and r["ok_drift"] and r["ok_new_ci"]
        rows.append(r)
    s = pd.DataFrame(rows)
    order = {c: i for i, c in enumerate(dict.fromkeys(d.condition))}
    return s.sort_values(["graph", "shift"], kind="stable").sort_values(
        ["graph", "shift", "condition"], key=lambda col: col.map(order) if col.name ==
        "condition" else col, kind="stable")


def md_main(s: pd.DataFrame) -> str:
    out = ["| graph | shift | condition | **held-out flip %** | replay flip % | drift (hyp.) "
           "| drift freedom (× C) | Δnew vs A (pts) | Δheld vs B (pts) "
           "| success (mean / CI rule) |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in s.itertuples():
        mark = ("**yes**" if r.success else "no") + " / " + (
            "**yes**" if r.success_ci else "no")
        held = fmt(r.flip_heldout, r.flip_heldout_ci)
        out.append(
            f"| {r.graph} | {r.shift:g} | {r.condition} | **{held}** "
            f"| {fmt(r.flip_replay, r.flip_replay_ci)} "
            f"| {fmt(r.drift_replay, r.drift_replay_ci, 1, 3)} "
            f"| {fmt(r.drift_free, r.drift_free_ci, 1, 2)} "
            f"| {fmt(r.d_new_vs_A, r.d_new_vs_A_ci, 100, 1)} "
            f"| {fmt(r.d_held_vs_B, r.d_held_vs_B_ci, 100, 2)} | {mark} |")
    return "\n".join(out)


def md_cost(d: pd.DataFrame) -> str:
    """8a point 5 redone: new-task cost of anchoring, paired vs A, with 95% CIs."""
    out = ["| condition | hk 0.75 | hk 1.0 | mesh 0.75 | mesh 1.0 "
           "| pooled (per-seed mean of 4 cells) |",
           "|---|---|---|---|---|---|"]
    for c in dict.fromkeys(d.condition):
        if c == "A":
            continue
        cells = []
        for g in ("hk", "mesh"):
            for sh in (0.75, 1.0):
                x = d[(d.graph == g) & (d["shift"] == sh) & (d.condition == c)].d_new_vs_A
                cells.append(fmt(*ci(x), 100, 1) if len(x) else "-")
        per_seed = d[d.condition == c].groupby("seed").d_new_vs_A.mean()  # seeds = units
        cells.append(fmt(*ci(per_seed), 100, 1))
        out.append(f"| {c} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def plot(s: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cells = [(g, sh) for g in ("hk", "mesh") for sh in sorted(s["shift"].unique())]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.2), squeeze=False)
    names = ["B  distance", "C  region hinge (m)", "C+noise (σ)", "C+B (λ)", "C+noise+B"]
    for ax, (g, sh) in zip(axes.ravel(), cells, strict=True):
        x = s[(s.graph == g) & (s["shift"] == sh) & (s.condition != "A")]
        b = x[x.condition == "B"].iloc[0]
        ax.axhspan(0, 100 * b.flip_heldout, xmin=0, xmax=1, color="#f3f8f1", zorder=0)
        ax.axhline(100 * b.flip_heldout, color=INK2, lw=0.8, ls="--", zorder=1)
        ax.axvline(0.5, color=INK2, lw=0.8, ls=":", zorder=1)
        seen = set()
        for r in x.itertuples():
            f = family(r.condition)
            ax.errorbar(r.drift_free, 100 * r.flip_heldout, xerr=r.drift_free_ci,
                        yerr=100 * r.flip_heldout_ci, fmt="o", ms=7, color=SERIES[f],
                        mec="white", mew=1.2, elinewidth=1.2, capsize=0, zorder=3,
                        label=names[f] if f not in seen else None)
            seen.add(f)
            tag = r.condition.split(" ", 1)[1] if " " in r.condition else r.condition
            ax.annotate(tag, (r.drift_free, 100 * r.flip_heldout), xytext=(5, 4),
                        textcoords="offset points", fontsize=7, color=INK2)
        ax.set_title(f"{g}1k, shift {sh:g}", loc="left", fontsize=10, color=INK)
        ax.set_xlabel("drift freedom: replay drift / C's (C = 1)", fontsize=8.5, color=INK2)
        ax.set_ylabel("held-out old inputs flipped (%)", fontsize=8.5, color=INK2)
        ax.set_ylim(bottom=0)
        ax.set_xlim(left=0)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=8)
    axes[0][0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.text(0.01, 0.005, "Shaded: held-out flips at or below B's (dashed). Dotted: half of C's "
             "drift. Success = shaded and right of dotted. Bars: 95% CI over seeds. A (no anchor, "
             "19-43% held-out flips) is off-scale; new-task cost is in the tables.",
             fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    d = load()
    s = summarize(d)
    s.to_csv(OUT / "summary.csv", index=False)
    seeds = sorted(int(v) for v in d.seed.unique())
    num = d[["nan_steps", "nan_outputs", "near_edge_outputs", "route_ties",
             "stop_ne_voronoi"]].sum()
    text = [f"Seeds: {seeds} (n = {len(seeds)}); mean ± 95% t-CI half-width.\n",
            "### All conditions\n", md_main(s),
            "\n### New-task cost of anchoring, paired vs A (points, 95% CI)\n", md_cost(d),
            "\n### Numerics (all sleep evaluations)\n",
            " | ".join(f"{k} {int(v)}" for k, v in num.items())]
    (OUT / "tables.md").write_text("\n".join(text) + "\n")
    plot(s, HERE / "heldout_vs_drift.png")
    print("\n".join(text))


if __name__ == "__main__":
    main()
