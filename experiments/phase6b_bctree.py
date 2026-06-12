"""Phase 6b: betweenness-centrality spanning trees - the JEA stretch lever.

Phase 6a measured greedy walking the spanning tree for ~85% of its steps,
so stretch is tree detours and a better tree should pay. Blasius et al.
(JEA 2020) found the tree choice dominates stretch (random 37.5% -> BFS
18.2% -> BC-tree 14.0% average): put high-betweenness edges (the ones
shortest paths actually use) in the tree, and tree routes become short
routes. Here: 3D Sarkar on the BFS tree (the Phase 5h/6a control) vs the
same construction on a maximum spanning tree under approximate edge
betweenness (256 pivots).

Watch-item recorded in advance: BC-trees can be deeper than BFS trees,
shrinking tau - 3D separation headroom should absorb it, but success is
asserted, not assumed. Primary metric: paired sign test on stretch over
queries both variants deliver; McNemar guards success.

Results: results/phase6b_bctree.csv

Run: uv run python experiments/phase6b_bctree.py
"""

import random
import time
from pathlib import Path

import networkx as nx
import pandas as pd
from scipy.stats import binomtest

from compass.embedding import sarkar_nd_coords
from compass.embedding.sarkar import _approx_center, _bfs_tree
from compass.graph import (
    bc_bfs_tree,
    bc_spanning_tree,
    from_networkx,
    hyperbolic_geometric_graph,
)
from compass.routing import (
    dijkstra,
    greedy,
    greedy_bidirectional,
    hyperbolic_distance_score,
    reverse_adjacency,
)

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
SEED = 42
N_QUERIES = 300


def tree_depth(tree_source: dict) -> int:
    root = _approx_center(tree_source)
    _children, parent, order = _bfs_tree(tree_source, root)
    depth = {root: 0}
    out = 0
    for v in order[1:]:
        depth[v] = depth[parent[v]] + 1
        out = max(out, depth[v])
    return out


def main() -> None:
    graphs = {
        "ba1k": nx.barabasi_albert_graph(1000, 2, seed=SEED),
        "hk1k": nx.powerlaw_cluster_graph(1000, 2, 0.3, seed=SEED),
        "ba8k": nx.barabasi_albert_graph(8000, 2, seed=SEED),
        "hk8k": nx.powerlaw_cluster_graph(8000, 2, 0.3, seed=SEED),
        "pso2k": hyperbolic_geometric_graph(n=2000, gamma=2.5, avg_degree=6.0, seed=SEED),
    }
    rows = []
    for gname, graph in graphs.items():
        sub = from_networkx(graph)
        radj = reverse_adjacency(sub.adj)

        t0 = time.perf_counter()
        bc_tree = bc_spanning_tree(sub.adj, k_samples=256, seed=SEED)
        bcbfs_tree = bc_bfs_tree(sub.adj, k_samples=256, seed=SEED)
        bc_secs = time.perf_counter() - t0
        embeddings = {
            "s3d-bfs": sarkar_nd_coords(sub.adj, dim=3, seed=SEED),
            "s3d-bc": sarkar_nd_coords(sub.adj, dim=3, seed=SEED, tree_adj=bc_tree),
            "s3d-bcbfs": sarkar_nd_coords(
                sub.adj, dim=3, seed=SEED, tree_adj=bcbfs_tree
            ),
        }
        print(
            f"\n=== {gname}: {len(sub.adj)} nodes; trees {bc_secs:.0f}s; depth "
            f"bfs {tree_depth(sub.adj)} / bc {tree_depth(bc_tree)} / "
            f"bcbfs {tree_depth(bcbfs_tree)} ==="
        )

        rng = random.Random(SEED)
        nodes = list(sub.adj)
        queries = [tuple(rng.sample(nodes, 2)) for _ in range(N_QUERIES)]
        optimal = {}

        def run(name, fn, gname=gname, queries=queries, optimal=optimal):
            for q in queries:
                r = fn(*q)
                if name == "dijkstra":
                    optimal[q] = r.cost
                rows.append(
                    {
                        "graph": gname,
                        "algorithm": name,
                        "source": q[0],
                        "target": q[1],
                        "success": r.success,
                        "nodes_explored": r.nodes_explored,
                        "stretch": r.cost / optimal[q] if r.success else None,
                    }
                )

        run("dijkstra", lambda s, t, a=sub.adj: dijkstra(a, s, t))
        for ename, coords in embeddings.items():
            run(
                f"greedy/{ename}",
                lambda s, t, a=sub.adj, c=coords: greedy(
                    a, c, s, t, score=hyperbolic_distance_score
                ),
            )
            run(
                f"bi/{ename}",
                lambda s, t, a=sub.adj, c=coords, ra=radj: greedy_bidirectional(
                    a, c, s, t, score=hyperbolic_distance_score, radj=ra
                ),
            )

        part = pd.DataFrame([r for r in rows if r["graph"] == gname])
        header = f"{'algorithm':<16} {'success':>8} {'explored':>9} {'stretch':>8}"
        print(header)
        print("-" * len(header))
        for name in part["algorithm"].unique():
            p = part[part["algorithm"] == name]
            ok = p[p["success"]]
            print(
                f"{name:<16} {p['success'].mean():>7.1%} "
                f"{p['nodes_explored'].mean():>9.0f} {ok['stretch'].mean():>8.2f}"
            )

    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "phase6b_bctree.csv"
    df.to_csv(out, index=False)

    print("\npaired tests vs the bfs tree (same queries)")
    for gname in graphs:
        part = df[df["graph"] == gname]
        for variant in ("s3d-bc", "s3d-bcbfs"):
          for proto in ("greedy", "bi"):
            a = part[part["algorithm"] == f"{proto}/{variant}"].set_index(["source", "target"])
            b = part[part["algorithm"] == f"{proto}/s3d-bfs"].set_index(["source", "target"])
            j = a[["success", "stretch"]].join(
                b[["success", "stretch"]], lsuffix="_bc", rsuffix="_bfs"
            )
            wins = int((j["success_bc"] & (~j["success_bfs"])).sum())
            losses = int(((~j["success_bc"]) & j["success_bfs"]).sum())
            p_succ = (
                "n/a" if wins + losses == 0
                else f"{binomtest(wins, wins + losses, 0.5).pvalue:.2e}"
            )
            both = j[j["success_bc"] & j["success_bfs"]]
            better = int((both["stretch_bc"] < both["stretch_bfs"] - 1e-12).sum())
            worse = int((both["stretch_bc"] > both["stretch_bfs"] + 1e-12).sum())
            p_str = (
                "n/a" if better + worse == 0
                else f"{binomtest(better, better + worse, 0.5).pvalue:.2e}"
            )
            print(
                f"  {gname:>6} {variant:<9} {proto}: success +{wins}/-{losses} "
                f"(p={p_succ}); stretch better/worse {better}/{worse} (p={p_str})"
            )

    print(f"\nraw results written to {out}")


if __name__ == "__main__":
    main()
