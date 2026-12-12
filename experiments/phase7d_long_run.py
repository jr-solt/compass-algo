"""Phase 7d: run the 7c winners long - where does `copy` plateau, and does random
turnover catch up given enough time?

Same task, substrate and parameters as phase7c_point_learning.py; only the length
changes (50k steps, eval every 5k). Conditions: copy, random, dense (K=200
reference). Both assembly layouts. One seed per process.

Run: uv run python experiments/phase7d_long_run.py SEED   (e.g. 1, 2 in parallel)
     uv run python experiments/phase7d_long_run.py SEED TASK 150000   (copy only, one
         task, longer - the plateau check; writes phase7d_plateau_TASK.csv)
     uv run python experiments/phase7d_long_run.py 0      (merge + summarize)
Results: results/phase7d_long_run.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import phase7c_point_learning as p7c  # sibling experiment module

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
STEPS = 50_000
EVAL_EVERY = 5_000


def main() -> None:
    seed = int(sys.argv[1])
    if seed == 0:
        df = pd.concat(pd.read_csv(f) for f in sorted(RESULTS_DIR.glob("phase7d_seed*.csv")))
        df.to_csv(RESULTS_DIR / "phase7d_long_run.csv", index=False)
        cols = ["mate_frac", "auc"]
        curve = df.groupby(["task", "condition", "step"])[cols].mean().unstack("step")
        print(curve.round(3).to_string())
        return
    if len(sys.argv) == 4:  # plateau check: copy only, one task
        kind, steps = sys.argv[2], int(sys.argv[3])
        p7c.STEPS, p7c.EVAL_EVERY = steps, steps // 6
        w_ = p7c.World(p7c.SEED + seed)
        w_.groups = {kind: w_.assemblies(kind)}
        rows = []
        p7c.run(w_, kind, "copy", p7c.SEED + 100 * seed, rows)
        pd.DataFrame(rows).to_csv(RESULTS_DIR / f"phase7d_plateau_{kind}.csv", index=False)
        print(pd.DataFrame(rows)[["step", "mate_frac", "auc"]].round(3).to_string(index=False))
        return
    p7c.STEPS, p7c.EVAL_EVERY = STEPS, EVAL_EVERY
    w_ = p7c.World(p7c.SEED + seed)
    w_.groups = {"random": w_.assemblies("random"), "spatial": w_.assemblies("spatial")}
    rows: list = []
    for kind in ("random", "spatial"):
        for cond in ("copy", "random", "dense"):
            p7c.run(w_, kind, cond, p7c.SEED + 100 * seed, rows)
            pd.DataFrame(rows).to_csv(RESULTS_DIR / f"phase7d_seed{seed}.csv", index=False)


if __name__ == "__main__":
    main()
