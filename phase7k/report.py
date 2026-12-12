"""Pool phase7k/out/ runs across seeds: summary tables (markdown) + the flip plot.

Run after one or more `run.py --seed N`:  uv run python phase7k/report.py
Writes phase7k/out/summary_tables.md and phase7k/flip_vs_margin.png.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run import MARGIN_BINS, OUT, plot_flips  # noqa: E402


def md(df: pd.DataFrame, index: bool = True) -> str:
    """Markdown table without the optional tabulate dependency."""
    if index:
        df = df.reset_index()
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        cells = [f"{v:.4g}" if isinstance(v, float) else str(v) for v in row]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def ms(x: pd.Series, pct: bool = True, nd: int = 1) -> str:
    k = 100.0 if pct else 1.0
    if len(x) == 1:
        return f"{k * x.iloc[0]:.{nd}f}"
    return f"{k * x.mean():.{nd}f} ± {k * x.std(ddof=1):.{nd}f}"


def main() -> None:
    tags = [""] + [a for a in sys.argv[1:]]  # optional extra tags, e.g. _lam1
    lines = []
    for tag in tags:
        sl = sorted(OUT.glob(f"sleep_seed*{tag}.csv"))
        sl = [p for p in sl if p.stem.removeprefix("sleep_seed").isdigit()] if tag == "" else sl
        if not sl:
            continue
        sleep = pd.concat(pd.read_csv(p) for p in sl)
        seeds = sorted(sleep.seed.unique())
        lines.append(f"\n### Sleep conditions{tag or ''} (seeds {seeds}; mean ± sd over seeds)\n")
        lines.append("| graph | shift | condition | flip, replay % | flip, held-out % | drift mean "
                     "| new-task acc % | shifted-old acc % | constrained / step % "
                     "| ever constrained % |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        order = {"A": 0, "B": 1}
        sleep["o"] = sleep.condition.map(order).fillna(2)
        for (g, sh, _, c), d in sleep.groupby(["graph", "shift", "o", "condition"], sort=True):
            lines.append(
                f"| {g} | {sh:g} | {c} | {ms(d.flip_replay, nd=2)} | {ms(d.flip_heldout, nd=2)} "
                f"| {ms(d.drift_mean, False, 3)} | {ms(d.new_acc)} | {ms(d.shifted_old_acc)} "
                f"| {ms(d.constrained_frac_per_step, nd=0)} | {ms(d.constrained_ever, nd=0)} |")
        num = sleep.groupby("graph")[["nan_steps", "nan_outputs", "near_edge_outputs",
                                      "route_stop_ties", "route_choice_ties",
                                      "stop_ne_voronoi"]].sum()
        num["max_out_radius"] = sleep.groupby("graph").max_out_radius.max()
        lines.append("\nNumerics over all sleep evaluations:\n")
        lines.append(md(num))
        if tag == "":
            fl = pd.concat(pd.read_csv(OUT / f"flips_seed{s}.csv.gz") for s in seeds)
            plot_flips(fl, sleep, HERE / "flip_vs_margin.png")
            fl = fl[fl.set == "replay"]
            fl["bin"] = pd.cut(fl.pre_margin, MARGIN_BINS, right=False)
            t = (fl.groupby(["graph", "shift", "condition", "bin"], observed=True)
                   .flip.agg(["mean", "size"]).reset_index())
            t["cell"] = (100 * t["mean"]).round(1).astype(str) + " (" + t["size"].astype(str) + ")"
            piv = t.pivot_table(index=["graph", "shift", "condition"], columns="bin",
                                values="cell", aggfunc="first")
            lines.append("\n### Flip rate % by pre-sleep margin (replayed inputs, pooled seeds; "
                         "n in parentheses)\n")
            lines.append(md(piv))

    # step 0 + step 1, all seeds
    summ = [json.loads(p.read_text()) for p in sorted(OUT.glob("summary_seed*.json"))
            if p.stem.removeprefix("summary_seed").isdigit()]
    rows0, rows1 = [], []
    for s in summ:
        for g in s["graphs"]:
            for samp in ("anchored", "radial", "boundary"):
                rows0.append({"seed": s["seed"], "graph": g["graph"], "sample": samp,
                              **{k: v for k, v in g["step0"][samp].items()}})
            if "step1" in g:
                rows1.append({"seed": s["seed"], "graph": g["graph"],
                              **{k: v for k, v in g["step1"].items() if k != "numerics"},
                              "target_r_median": g["target_radius"]["median"],
                              "target_r_max": g["target_radius"]["max"]})
    lines.append("\n### Step 0 (per seed)\n")
    lines.append(md(pd.DataFrame(rows0), index=False))
    b0 = pd.concat(pd.read_csv(p) for p in sorted(OUT.glob("step0_bins_seed*.csv")))
    b0["inconsistent_n"] = (b0.inconsistent * b0.points).round().astype(int)
    agg = b0.groupby(["graph", "sample", "bin"], sort=False)[["points", "inconsistent_n"]].sum()
    lines.append("\n### Step 0 inconsistency by margin d(2nd) - d(nearest) (all seeds pooled)\n")
    lines.append(md(agg))
    lines.append("\n### Step 1 (per seed)\n")
    lines.append(md(pd.DataFrame(rows1), index=False))
    lines.append("\nRuntimes (s): " + ", ".join(f"seed {s['seed']}: {s['total_seconds']:.0f}"
                                                for s in summ))
    (OUT / "summary_tables.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
