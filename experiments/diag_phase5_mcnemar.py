"""McNemar paired tests for Phase 5: bi/X vs greedy/X on the same queries."""

from pathlib import Path

import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_csv(ROOT / "results" / "phase5_bidirectional.csv")

for gname in df["graph"].unique():
    part = df[df["graph"] == gname]
    embs = sorted(
        {a.split("/", 1)[1] for a in part["algorithm"].unique() if a.startswith("bi/")}
    )
    for emb in embs:
        uni = part[part["algorithm"] == f"greedy/{emb}"].set_index(["source", "target"])
        bi = part[part["algorithm"] == f"bi/{emb}"].set_index(["source", "target"])
        joined = uni[["success"]].join(bi[["success"]], lsuffix="_uni", rsuffix="_bi")
        b = int(((~joined["success_uni"]) & joined["success_bi"]).sum())  # bi rescues
        c = int((joined["success_uni"] & (~joined["success_bi"])).sum())  # bi loses
        if b + c == 0:
            print(f"{gname:>7} {emb:<11} no discordant pairs")
            continue
        p = binomtest(b, b + c, 0.5).pvalue
        print(
            f"{gname:>7} {emb:<11} rescued={b:>3} lost={c:>2} "
            f"McNemar-exact p={p:.2e}"
        )
