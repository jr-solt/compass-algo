"""Phase 6i diagnostic: where do float64-polar strict greedy routes get stuck?

Hypothesis: polar resolves radius but not fine angle, so ascending toward
the LCA (coarse angles) works and only *descending* to a deep target
fails. Classify each stuck node relative to the tree path s -> LCA -> t:
on the descent leg (LCA..t), the ascent leg (s..LCA), or off the path.
"""

import random

import networkx as nx
from phase6i_polar_depth import GRAPHML, SEED, undirected

from compass.embedding.blasius import FLOAT64, blasius_polar, polar_cosh_distance, spanning_tree
from compass.graph import from_networkx, from_osm_graphml
from compass.routing import greedy_strict


def ancestors(tree, v):
    out = [v]
    while tree.parent[out[-1]] is not None:
        out.append(tree.parent[out[-1]])
    return out


def main():
    graphs = {
        "tree4k": from_networkx(nx.random_labeled_tree(4000, seed=SEED)).adj,
        "athens-und": undirected(from_osm_graphml(GRAPHML).adj),
    }
    for gname, adj in graphs.items():
        tree = spanning_tree(adj)
        depth = {tree.root: 0}
        for v in tree.order[1:]:
            depth[v] = depth[tree.parent[v]] + 1
        coords = blasius_polar(adj, FLOAT64, tree)
        rng = random.Random(SEED)
        nodes = list(adj)
        counts = {"descent": 0, "ascent": 0, "off-path": 0}
        lca_d, stuck_d, t_d, lca_r = [], [], [], []
        fork_r, stuck_r, fork_d = [], [], []
        for _ in range(300):
            s, t = rng.sample(nodes, 2)
            r = greedy_strict(adj, coords, s, t, polar_cosh_distance)
            if r.success:
                continue
            stuck = r.path[-1]
            As, At = ancestors(tree, s), ancestors(tree, t)
            sAt = set(At)
            lca = next(a for a in As if a in sAt)
            down = set(At[: At.index(lca) + 1])
            up = set(As[: As.index(lca) + 1])
            key = "descent" if stuck in down else "ascent" if stuck in up else "off-path"
            counts[key] += 1
            lca_d.append(depth[lca])
            stuck_d.append(depth[stuck])
            t_d.append(depth[t])
            lca_r.append(coords[lca][0])
            # wrong turn: deepest common ancestor of the stuck node and t
            Ak = ancestors(tree, stuck)
            fork = next(a for a in Ak if a in sAt)
            fork_r.append(coords[fork][0])
            stuck_r.append(coords[stuck][0])
            fork_d.append(depth[fork])
        n = sum(counts.values())
        def med(x):
            return sorted(x)[len(x) // 2]
        print(f"{gname}: {n} failures  {counts}")
        print(
            f"  median depth: LCA {med(lca_d)}  stuck {med(stuck_d)}  target {med(t_d)};"
            f"  median LCA radius {med(lca_r):.1f}"
        )
        def q(x, f):
            return sorted(x)[int(f * (len(x) - 1))]
        print(
            f"  wrong-turn (fork with target path) depth median {med(fork_d)}; fork radius "
            f"p10/med/p90 {q(fork_r, 0.1):.1f}/{med(fork_r):.1f}/{q(fork_r, 0.9):.1f};"
            f"  stuck radius med {med(stuck_r):.1f}"
        )
        below = sum(a >= b for a, b in zip(stuck_d, lca_d, strict=True))
        print(f"  stuck node at/below LCA depth: {below}/{n}")


if __name__ == "__main__":
    main()
