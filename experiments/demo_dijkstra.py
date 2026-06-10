"""Run Dijkstra on a seeded toy graph and visualize one route.

Prints cost and nodes-explored for a few queries, then saves a figure of the
graph with the last route highlighted to results/dijkstra_demo.png.

Run: uv run python experiments/demo_dijkstra.py
"""

import random
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx

from compass.graph import from_networkx, toy_geometric_graph
from compass.routing import dijkstra

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
SEED = 42


def main() -> None:
    graph = toy_geometric_graph(n=60, radius=0.22, seed=SEED)
    sub = from_networkx(graph)
    print(f"toy graph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")

    rng = random.Random(SEED)
    nodes = list(graph.nodes)
    queries = []
    for _ in range(5):
        source, target = rng.sample(nodes, 2)
        result = dijkstra(sub.adj, source, target)
        queries.append((source, target, result))
        print(
            f"{source:>3} -> {target:<3}  cost={result.cost:.3f}  "
            f"hops={len(result.path) - 1}  nodes_explored={result.nodes_explored}"
        )

    # draw the longest route on top of the graph
    source, target, result = max(queries, key=lambda q: len(q[2].path))
    RESULTS_DIR.mkdir(exist_ok=True)
    pos = nx.get_node_attributes(graph, "pos")
    route_edges = list(zip(result.path, result.path[1:], strict=False))

    fig, ax = plt.subplots(figsize=(8, 8))
    nx.draw_networkx_edges(graph, pos, ax=ax, edge_color="lightgray")
    nx.draw_networkx_nodes(graph, pos, ax=ax, node_size=40, node_color="lightsteelblue")
    nx.draw_networkx_edges(graph, pos, edgelist=route_edges, ax=ax, edge_color="red", width=2.5)
    nx.draw_networkx_nodes(
        graph, pos, nodelist=[source, target], ax=ax, node_size=120, node_color="red"
    )
    ax.set_title(
        f"Dijkstra {source} -> {target}: cost {result.cost:.3f}, "
        f"{result.nodes_explored}/{graph.number_of_nodes()} nodes explored"
    )
    ax.set_axis_off()
    out = RESULTS_DIR / "dijkstra_demo.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"figure saved to {out}")


if __name__ == "__main__":
    main()
