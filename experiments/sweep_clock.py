"""Sweep the clock-blend weight on sparse toy graphs.

Only the beta/alpha ratio matters for ranking, so the sweep is over
w = beta / (alpha + beta): w=0 is dial-only (distance), w=1 is angle-only,
for both dial scales. Run on sparse near-threshold graphs (3 seeds x 200
queries) where plain greedy has real headroom. Results are printed and
written to results/sweep_clock.csv.

Run: uv run python experiments/sweep_clock.py
"""

import random
from pathlib import Path

import pandas as pd

from compass.graph import from_networkx, toy_geometric_graph
from compass.routing import approx_diameter, clock_score, dijkstra, greedy, greedy_backtrack

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
SEEDS = [1, 7, 42]
N_QUERIES = 200
WEIGHTS = [0.0, 0.25, 0.5, 0.75, 1.0]


def main() -> None:
    rows = []
    for seed in SEEDS:
        graph = toy_geometric_graph(n=100, radius=0.15, seed=seed)
        sub = from_networkx(graph)
        y = approx_diameter(sub.adj)
        rng = random.Random(seed)
        nodes = list(graph.nodes)
        queries = [tuple(rng.sample(nodes, 2)) for _ in range(N_QUERIES)]
        optimal = {q: dijkstra(sub.adj, *q).cost for q in queries}

        for scale in ("linear", "log"):
            for w in WEIGHTS:
                score = clock_score(alpha=1.0 - w, beta=w, y=y, scale=scale)
                for router_name, router in (
                    ("greedy", greedy),
                    ("backtrack", greedy_backtrack),
                ):
                    for source, target in queries:
                        r = router(sub.adj, sub.coords, source, target, score=score)
                        rows.append(
                            {
                                "seed": seed,
                                "scale": scale,
                                "w": w,
                                "router": router_name,
                                "source": source,
                                "target": target,
                                "success": r.success,
                                "nodes_explored": r.nodes_explored,
                                "stretch": r.cost / optimal[(source, target)]
                                if r.success
                                else None,
                                "backtracks": r.backtracks,
                            }
                        )

    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "sweep_clock.csv"
    df.to_csv(out, index=False)

    summary = (
        df.groupby(["router", "scale", "w"])
        .agg(
            success=("success", "mean"),
            explored=("nodes_explored", "mean"),
            stretch=("stretch", "mean"),
            backtracks=("backtracks", "mean"),
        )
        .round({"success": 3, "explored": 1, "stretch": 2, "backtracks": 2})
    )
    print(f"sparse toy graphs, n=100 r=0.15, seeds {SEEDS}, {N_QUERIES} queries each")
    print("w = beta/(alpha+beta): 0 = dial-only, 1 = angle-only\n")
    print(summary.to_string())
    print(f"\nraw results written to {out}")


if __name__ == "__main__":
    main()
