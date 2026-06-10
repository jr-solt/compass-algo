"""Phase 2: does geometric routing survive layout-generated coordinates?

Reruns the clock-blend sweep on sparse toy graphs with three coordinate
sources: ground-truth positions, Kamada-Kawai (distance-respecting), and
spring layout (topology-only -- the harshest distortion). Linear dial only
(the log dial was shown equivalent at this scale), y calibrated per
coordinate source via coords_diameter.

Results: results/phase2_embeddings.csv

Run: uv run python experiments/phase2_embeddings.py
"""

import random
from pathlib import Path

import pandas as pd

from compass.embedding import kamada_kawai_coords, spring_coords
from compass.graph import from_networkx, toy_geometric_graph
from compass.routing import clock_score, coords_diameter, dijkstra, greedy, greedy_backtrack

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
SEEDS = [1, 7, 42]
N_QUERIES = 200
WEIGHTS = [0.0, 0.25, 0.5, 0.75, 1.0]


def main() -> None:
    rows = []
    for seed in SEEDS:
        graph = toy_geometric_graph(n=100, radius=0.15, seed=seed)
        sub = from_networkx(graph)
        sources = {
            "true": sub.coords,
            "kamada-kawai": kamada_kawai_coords(graph),
            "spring": spring_coords(graph, seed=seed),
        }
        rng = random.Random(seed)
        nodes = list(graph.nodes)
        queries = [tuple(rng.sample(nodes, 2)) for _ in range(N_QUERIES)]
        optimal = {q: dijkstra(sub.adj, *q).cost for q in queries}

        for coords_name, coords in sources.items():
            y = coords_diameter(coords)
            for w in WEIGHTS:
                score = clock_score(alpha=1.0 - w, beta=w, y=y, scale="linear")
                for router_name, router in (
                    ("greedy", greedy),
                    ("backtrack", greedy_backtrack),
                ):
                    for source, target in queries:
                        r = router(sub.adj, coords, source, target, score=score)
                        rows.append(
                            {
                                "seed": seed,
                                "coords": coords_name,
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
    out = RESULTS_DIR / "phase2_embeddings.csv"
    df.to_csv(out, index=False)

    print(f"sparse toy graphs, n=100 r=0.15, seeds {SEEDS}, {N_QUERIES} queries each")
    print("w = beta/(alpha+beta): 0 = dial-only (distance), 1 = angle-only\n")
    for router_name in ("greedy", "backtrack"):
        part = df[df["router"] == router_name]
        for metric in ("success", "stretch", "nodes_explored"):
            pivot = part.pivot_table(index="coords", columns="w", values=metric).round(
                3 if metric == "success" else 2
            )
            print(f"{router_name} -- {metric}")
            print(pivot.to_string(), "\n")

    print(f"raw results written to {out}")


if __name__ == "__main__":
    main()
