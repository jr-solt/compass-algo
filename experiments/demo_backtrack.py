"""Aggregate comparison: Dijkstra vs greedy vs greedy+backtracking.

Runs all three routers on the same 200 random queries over the seeded toy
graph and prints success rate, mean nodes explored, mean stretch (cost /
optimal, successful queries only), and mean backtracks.

Run: uv run python experiments/demo_backtrack.py
"""

import random
import statistics

from compass.graph import from_networkx, toy_geometric_graph
from compass.routing import dijkstra, greedy, greedy_backtrack

SEED = 42
N_QUERIES = 200


def run_graph(label: str, n: int, radius: float) -> None:
    graph = toy_geometric_graph(n=n, radius=radius, seed=SEED)
    sub = from_networkx(graph)
    rng = random.Random(SEED)
    nodes = list(graph.nodes)
    queries = [tuple(rng.sample(nodes, 2)) for _ in range(N_QUERIES)]

    routers = {
        "dijkstra": lambda s, t: dijkstra(sub.adj, s, t),
        "greedy (angle)": lambda s, t: greedy(sub.adj, sub.coords, s, t),
        "greedy+backtrack": lambda s, t: greedy_backtrack(sub.adj, sub.coords, s, t),
    }

    optimal = {q: dijkstra(sub.adj, *q).cost for q in queries}

    print(
        f"{label}: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges, "
        f"{N_QUERIES} random queries, seed {SEED}\n"
    )
    header = f"{'algorithm':<18} {'success':>8} {'explored':>9} {'stretch':>8} {'backtracks':>11}"
    print(header)
    print("-" * len(header))

    for name, route in routers.items():
        results = [route(s, t) for s, t in queries]
        ok = [r for r in results if r.success]
        success_rate = len(ok) / len(results)
        mean_explored = statistics.mean(r.nodes_explored for r in results)
        mean_stretch = statistics.mean(
            r.cost / optimal[q] for q, r in zip(queries, results, strict=False) if r.success
        )
        mean_backtracks = statistics.mean(r.backtracks for r in results)
        print(
            f"{name:<18} {success_rate:>7.1%} {mean_explored:>9.1f} "
            f"{mean_stretch:>8.2f} {mean_backtracks:>11.2f}"
        )
    print()


def main() -> None:
    run_graph("dense toy graph", n=60, radius=0.22)
    # near the connectivity threshold dead ends are common: greedy gets
    # trapped and the backtracking variant has to earn its keep
    run_graph("sparse toy graph", n=100, radius=0.15)


if __name__ == "__main__":
    main()
