"""Four-way comparison: Dijkstra vs A* vs greedy vs greedy+backtracking.

Three blocks: dense/true coords, sparse/true coords, and sparse/Kamada-Kawai
coords. KK coordinates are rescaled so the embedding diameter matches the
graph diameter; A*'s straight-line heuristic is then scale-comparable
(admissible with true coords, approximately so with rescaled KK).

Run: uv run python experiments/demo_astar.py
"""

import random
import statistics

from compass.embedding import kamada_kawai_coords
from compass.graph import from_networkx, toy_geometric_graph
from compass.routing import (
    approx_diameter,
    astar,
    coords_diameter,
    dijkstra,
    distance_score,
    greedy,
    greedy_backtrack,
)

SEEDS = [1, 7, 42]
N_QUERIES = 200


def run_block(label: str, n: int, radius: float, use_kk: bool) -> None:
    stats: dict[str, list] = {}
    for seed in SEEDS:
        graph = toy_geometric_graph(n=n, radius=radius, seed=seed)
        sub = from_networkx(graph)
        if use_kk:
            coords = kamada_kawai_coords(graph)
            rescale = approx_diameter(sub.adj) / coords_diameter(coords)
            coords = {node: p * rescale for node, p in coords.items()}
        else:
            coords = sub.coords

        routers = {
            "dijkstra": lambda s, t, a=sub.adj: dijkstra(a, s, t),
            "astar": lambda s, t, a=sub.adj, c=coords: astar(a, c, s, t),
            "greedy (dial)": lambda s, t, a=sub.adj, c=coords: greedy(
                a, c, s, t, score=distance_score
            ),
            "dial+backtrack": lambda s, t, a=sub.adj, c=coords: greedy_backtrack(
                a, c, s, t, score=distance_score
            ),
        }

        rng = random.Random(seed)
        nodes = list(graph.nodes)
        queries = [tuple(rng.sample(nodes, 2)) for _ in range(N_QUERIES)]
        optimal = {q: dijkstra(sub.adj, *q).cost for q in queries}
        for name, route in routers.items():
            for q in queries:
                r = route(*q)
                stats.setdefault(name, []).append(
                    (r.success, r.nodes_explored, r.cost / optimal[q] if r.success else None)
                )

    print(f"{label} ({len(SEEDS)} seeds x {N_QUERIES} queries)")
    header = f"{'algorithm':<16} {'success':>8} {'explored':>9} {'stretch':>8}"
    print(header)
    print("-" * len(header))
    for name, rows in stats.items():
        success = statistics.mean(s for s, _, _ in rows)
        explored = statistics.mean(e for _, e, _ in rows)
        stretch = statistics.mean(st for _, _, st in rows if st is not None)
        print(f"{name:<16} {success:>7.1%} {explored:>9.1f} {stretch:>8.2f}")
    print()


def main() -> None:
    run_block("dense, true coordinates (n=60, r=0.22)", 60, 0.22, use_kk=False)
    run_block("sparse, true coordinates (n=100, r=0.15)", 100, 0.15, use_kk=False)
    run_block("sparse, Kamada-Kawai coordinates (n=100, r=0.15)", 100, 0.15, use_kk=True)


if __name__ == "__main__":
    main()
