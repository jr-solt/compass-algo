"""Compare greedy angle routing against Dijkstra on the same toy-graph queries.

Prints both algorithms side by side per query (stretch = greedy cost /
optimal cost), then saves a figure overlaying both routes for the longest
successful query to results/greedy_vs_dijkstra.png.

Run: uv run python experiments/demo_greedy.py
"""

import random
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx

from compass.graph import from_networkx, toy_geometric_graph
from compass.routing import dijkstra, greedy

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
SEED = 42


def main() -> None:
    graph = toy_geometric_graph(n=60, radius=0.22, seed=SEED)
    sub = from_networkx(graph)
    print(f"toy graph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges\n")
    print(f"{'query':>10}  {'dijkstra':>22}  {'greedy (angle)':>28}")

    rng = random.Random(SEED)
    nodes = list(graph.nodes)
    drawable = []
    for _ in range(5):
        source, target = rng.sample(nodes, 2)
        dj = dijkstra(sub.adj, source, target)
        gr = greedy(sub.adj, sub.coords, source, target)
        if gr.success:
            verdict = (
                f"cost={gr.cost:.3f} explored={gr.nodes_explored:>2} "
                f"stretch={gr.cost / dj.cost:.2f}"
            )
            drawable.append((source, target, dj, gr))
        else:
            verdict = f"FAILED after {gr.nodes_explored} nodes"
        print(
            f"{source:>4} -> {target:<3}  "
            f"cost={dj.cost:.3f} explored={dj.nodes_explored:>2}  {verdict:>28}"
        )

    if not drawable:
        print("\nno successful greedy route to draw")
        return

    source, target, dj, gr = max(drawable, key=lambda q: len(q[2].path))
    RESULTS_DIR.mkdir(exist_ok=True)
    pos = nx.get_node_attributes(graph, "pos")

    fig, ax = plt.subplots(figsize=(8, 8))
    nx.draw_networkx_edges(graph, pos, ax=ax, edge_color="lightgray")
    nx.draw_networkx_nodes(graph, pos, ax=ax, node_size=40, node_color="lightsteelblue")
    dj_edges = list(zip(dj.path, dj.path[1:], strict=False))
    gr_edges = list(zip(gr.path, gr.path[1:], strict=False))
    nx.draw_networkx_edges(graph, pos, edgelist=dj_edges, ax=ax, edge_color="red", width=3)
    nx.draw_networkx_edges(
        graph, pos, edgelist=gr_edges, ax=ax, edge_color="blue", width=2, style="dashed"
    )
    nx.draw_networkx_nodes(
        graph, pos, nodelist=[source, target], ax=ax, node_size=120, node_color="black"
    )
    ax.set_title(
        f"{source} -> {target}   "
        f"Dijkstra (red): cost {dj.cost:.3f}, {dj.nodes_explored} explored   "
        f"Greedy (blue): cost {gr.cost:.3f}, {gr.nodes_explored} explored"
    )
    ax.set_axis_off()
    out = RESULTS_DIR / "greedy_vs_dijkstra.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"\nfigure saved to {out}")


if __name__ == "__main__":
    main()
