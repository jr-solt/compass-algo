"""Diagnose Phase 5c: is the c3d gain dial content or an axis-stretch artifact?

On unit-weight graphs every edge has the same dial slope c, and
y_v - y_u = c (x_v - x_u) is solved *exactly* by y = c (x - mean(x)) - a
scaled copy of x, which dial_weight then amplifies to geographic RMS. If
corr(y, x) = +-1 there, the unit-weight "gains" over lmds16 are just an
anisotropic rescaling of the LMDS axes, not distance encoding.

The deconfounding control for pso2k-w: lmds-stretch, the same (x, a*(x -
mean), z) construction with *no* weight information. Whatever c3d beats
lmds-stretch by (paired McNemar, same queries) is the dial's real
contribution on the one graph whose weights carry genuine metric content.
"""

import random
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from compass.embedding import clock3d_coords, landmark_mds_coords
from compass.geometry.hyperbolic import poincare_distance
from compass.graph import from_networkx, hyperbolic_geometric_graph
from compass.routing import (
    angle_score,
    distance_score,
    greedy,
    greedy_bidirectional,
    reverse_adjacency,
)

SEED = 42
N_QUERIES = 300
ROOT = Path(__file__).resolve().parent.parent


def stretch_coords(lmds: dict) -> dict:
    """(x, a*(x-mean), z): the c3d construction with zero weight information."""
    nodes = list(lmds)
    geo = np.asarray([lmds[v][:2] for v in nodes], dtype=float)
    centered = geo - geo.mean(axis=0)
    geo_rms = float(np.sqrt((centered**2).sum(axis=1).mean()))
    y = centered[:, 0]
    y = y * (geo_rms / float(np.sqrt((y**2).mean())))
    return {v: np.array([geo[i, 0], y[i], geo[i, 1]]) for i, v in enumerate(nodes)}


def corr_report(gname: str, graph) -> None:
    sub = from_networkx(graph)
    lmds = landmark_mds_coords(sub.adj, k=16, seed=SEED)
    c3d = clock3d_coords(sub.adj, lmds, dial_weight=1.0)
    nodes = list(sub.adj)
    y = np.array([c3d[v][1] for v in nodes])
    x = np.array([lmds[v][0] for v in nodes])
    z = np.array([lmds[v][1] for v in nodes])
    print(f"{gname}: corr(y,x)={np.corrcoef(y, x)[0, 1]:+.4f}  "
          f"corr(y,z)={np.corrcoef(y, z)[0, 1]:+.4f}")


def main() -> None:
    import networkx as nx

    corr_report("ba1k (unit weights)", nx.barabasi_albert_graph(1000, 2, seed=SEED))

    pso = hyperbolic_geometric_graph(n=2000, gamma=2.5, avg_degree=6.0, seed=SEED)
    for u, v in pso.edges:
        pso.edges[u, v]["weight"] = poincare_distance(pso.nodes[u]["pos"], pso.nodes[v]["pos"])
    corr_report("pso2k-w (real weights)", pso)

    sub = from_networkx(pso)
    radj = reverse_adjacency(sub.adj)
    lmds = landmark_mds_coords(sub.adj, k=16, seed=SEED)
    c3d = clock3d_coords(sub.adj, lmds, dial_weight=1.0)
    stretch = stretch_coords(lmds)

    rng = random.Random(SEED)
    nodes = list(sub.adj)
    queries = [tuple(rng.sample(nodes, 2)) for _ in range(N_QUERIES)]

    print("\npso2k-w, c3d vs the no-weight stretch control (paired):")
    for sname, score in (("dist", distance_score), ("ang", angle_score)):
        for proto, router in (
            ("greedy", lambda a, c, s, t, sc: greedy(a, c, s, t, score=sc)),
            (
                "bi",
                lambda a, c, s, t, sc: greedy_bidirectional(
                    a, c, s, t, score=sc, radj=radj
                ),
            ),
        ):
            res = {}
            for ename, coords in (("c3d", c3d), ("stretch", stretch)):
                res[ename] = [
                    router(sub.adj, coords, s, t, score).success for s, t in queries
                ]
            wins = sum(a and not b for a, b in zip(res["c3d"], res["stretch"], strict=True))
            losses = sum(b and not a for a, b in zip(res["c3d"], res["stretch"], strict=True))
            sr_c = sum(res["c3d"]) / N_QUERIES
            sr_s = sum(res["stretch"]) / N_QUERIES
            verdict = "n/a" if wins + losses == 0 else (
                f"p={binomtest(wins, wins + losses, 0.5).pvalue:.2e}"
            )
            print(
                f"  {proto}-{sname:<4} c3d {sr_c:6.1%} vs stretch {sr_s:6.1%}  "
                f"wins={wins:>2} losses={losses:>2}  {verdict}"
            )


if __name__ == "__main__":
    main()
