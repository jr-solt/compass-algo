"""Phase 5d: compass routing in hyperbolic space - does the angle rule beat greedy there too?

On Athens true coordinates the compass rule (forward to the neighbor whose
*direction* is angularly closest to the target's) beats distance-greedy
25.7% vs 22.3% (bi: 45.0 vs 42.3). This asks the same question on the
hyperbolic side: hyperbolic_compass_score measures the angle at the
current node between the geodesics toward neighbor and target (conformal
model: Mobius-translate to the origin, measure a plain angle).

Expectation recorded in advance - genuinely uncertain, reasons both ways:
the correct tree child should align well in direction (for), but
Kleinberg's delivery guarantee is a *distance*-monotonicity theorem and
the compass rule ignores radial progress entirely, which is where Sarkar
embeddings carry most of their information (against).

Same graphs, queries, and protocols as Phase 5 (greedy + bidirectional);
McNemar exact, compass vs distance, paired per graph.

Results: results/phase5d_hyperbolic_compass.csv

Run: uv run python experiments/phase5d_hyperbolic_compass.py
"""

import random
import time
from pathlib import Path

import networkx as nx
import pandas as pd
from scipy.stats import binomtest

from compass.embedding import sarkar_coords
from compass.graph import from_networkx, hyperbolic_geometric_graph
from compass.routing import (
    dijkstra,
    greedy,
    greedy_bidirectional,
    hyperbolic_compass_score,
    hyperbolic_distance_score,
    reverse_adjacency,
)

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
SEED = 42
N_QUERIES = 300

SCORES = {"hdist": hyperbolic_distance_score, "hcomp": hyperbolic_compass_score}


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
        print(f"\n=== {gname}: {len(sub.adj)} nodes ===")
        radj = reverse_adjacency(sub.adj)

        embeddings = {"sarkar": sarkar_coords(sub.adj)}
        if gname == "pso2k":
            embeddings["truth"] = {node: pos for node, pos in graph.nodes(data="pos")}

        rng = random.Random(SEED)
        nodes = list(sub.adj)
        queries = [tuple(rng.sample(nodes, 2)) for _ in range(N_QUERIES)]
        optimal = {}

        def run(name, fn, gname=gname, queries=queries, optimal=optimal):
            for q in queries:
                t0 = time.perf_counter()
                r = fn(*q)
                ms = (time.perf_counter() - t0) * 1000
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
                        "ms": ms,
                    }
                )

        run("dijkstra", lambda s, t, a=sub.adj: dijkstra(a, s, t))
        for ename, coords in embeddings.items():
            for sname, score in SCORES.items():
                run(
                    f"greedy/{ename}-{sname}",
                    lambda s, t, a=sub.adj, c=coords, sc=score: greedy(a, c, s, t, score=sc),
                )
                run(
                    f"bi/{ename}-{sname}",
                    lambda s, t, a=sub.adj, c=coords, sc=score, ra=radj: greedy_bidirectional(
                        a, c, s, t, score=sc, radj=ra
                    ),
                )

        part = pd.DataFrame([r for r in rows if r["graph"] == gname])
        header = f"{'algorithm':<20} {'success':>8} {'explored':>9} {'stretch':>8} {'ms':>7}"
        print(header)
        print("-" * len(header))
        for name in part["algorithm"].unique():
            p = part[part["algorithm"] == name]
            ok = p[p["success"]]
            print(
                f"{name:<20} {p['success'].mean():>7.1%} {p['nodes_explored'].mean():>9.0f} "
                f"{ok['stretch'].mean():>8.2f} {p['ms'].mean():>7.1f}"
            )

    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "phase5d_hyperbolic_compass.csv"
    df.to_csv(out, index=False)

    print("\nMcNemar exact: compass vs distance (paired, same queries)")
    for gname in graphs:
        part = df[df["graph"] == gname]
        embs = {a.split("/", 1)[1].rsplit("-", 1)[0] for a in part["algorithm"] if "/" in a}
        for ename in sorted(embs):
            for proto in ("greedy", "bi"):
                a = part[part["algorithm"] == f"{proto}/{ename}-hcomp"].set_index(
                    ["source", "target"]
                )
                b = part[part["algorithm"] == f"{proto}/{ename}-hdist"].set_index(
                    ["source", "target"]
                )
                j = a[["success"]].join(b[["success"]], lsuffix="_c", rsuffix="_d")
                wins = int((j["success_c"] & (~j["success_d"])).sum())
                losses = int(((~j["success_c"]) & j["success_d"]).sum())
                verdict = "n/a" if wins + losses == 0 else (
                    f"p={binomtest(wins, wins + losses, 0.5).pvalue:.2e}"
                )
                print(
                    f"  {gname:>6} {proto}/{ename}: compass wins={wins:>3} "
                    f"losses={losses:>3}  {verdict}"
                )

    print(f"\nraw results written to {out}")


if __name__ == "__main__":
    main()
