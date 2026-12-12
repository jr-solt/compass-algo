"""Phase 7j: Dodger's object brain on a network of devices - failures and cost.

The agent: Dodger's current-best forage brain (`jr-solt/dodger`, imagine_brain.py
ObjectAgent with --shift learned --shared-error --chain 0.9 --delay 3). It sees a
32x32 frame through a 14x14 grid of 5x5 patches.

The device network ("eye sheet"): one device per patch position, 196 devices laid
out on the grid with small jitter, linked to devices within distance 1.5 (about the
8-neighbourhood), embedded with s3d-ada. What each part of the brain needs:
  * local: matching a patch to the shared patch types, opacity, per-position
    outcome links;
  * neighbour exchange (routed greedily): object windows (patch types within 3 grid
    cells) and shift learning (lit objects within 4 cells);
  * global (convergecast + broadcast on the BFS spanning tree from the embedding
    root): move scores, the shared error, and syncing the shared dictionaries.

Failure model, at step FAIL_AT of STEPS: dead devices lose their patch (it goes
blank) and their outcome links. Two repair policies:
  none    - coordinates and tree unchanged. A neighbour message counts only if
            greedy over live devices delivers it; a device whose tree path to the
            root is broken is cut off from every global sum (treated as blank).
  repair  - rebuild: re-embed the live graph and take a BFS tree from a live sink.
            Possible here at no cost to learned state, because this brain keys its
            state by grid position, not by network address.
Masked computation equals the original exactly when nothing is masked (checked).

Run (needs the dodger repo next to this one, or DODGER_DIR):
  uv run python experiments/phase7j_dodger_distributed.py base SEED      # train to FAIL_AT, save
  uv run python experiments/phase7j_dodger_distributed.py fail SEED SCENARIO POLICY
  uv run python experiments/phase7j_dodger_distributed.py cost SEED      # communication model
  uv run python experiments/phase7j_dodger_distributed.py merge
Results: results/phase7j_*.csv
"""

from __future__ import annotations

import copy
import os
import pickle
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from compass.embedding import sarkar_nd_coords
from compass.embedding.sarkar import _approx_center, _bfs_tree
from compass.graph import from_networkx

ROOT = Path(__file__).resolve().parent.parent
DODGER = Path(os.environ.get("DODGER_DIR", ROOT.parent / "dodger"))
sys.path.insert(0, str(DODGER))
from imagine_brain import ObjectAgent  # noqa: E402
from world import BallWorld  # noqa: E402

RESULTS_DIR = ROOT / "results"
CKPT_DIR = RESULTS_DIR / "phase7j_ckpt"
STEPS, FAIL_AT, WINDOW = 100_000, 60_000, 5_000
G = 14  # patch grid
AGENT_KW = dict(shift_mode="learned", shared_error=True, chain=0.9, delay=3, horizon=4)
SCENARIOS = ("none", "random10", "random30", "center4x4", "left3cols", "root5")


# ------------------------------------------------------------------ the eye sheet


def eye_graph(seed: int = 7) -> tuple[nx.Graph, np.ndarray]:
    rng = np.random.default_rng(seed)
    rc = np.array([(r, c) for r in range(G) for c in range(G)], float)
    xy = rc + rng.normal(0, 0.15, rc.shape)
    g = nx.Graph()
    g.add_nodes_from(range(G * G))
    d = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    for i, j in zip(*np.nonzero(np.triu(d <= 1.5, 1)), strict=True):
        g.add_edge(int(i), int(j))
    assert nx.is_connected(g)
    return g, xy


class Sheet:
    """Embedding, greedy routing and spanning tree over the (live) eye sheet."""

    def __init__(
        self,
        g: nx.Graph,
        alive: np.ndarray | None = None,
        reembed: bool = False,
        base: Sheet | None = None,
    ):
        self.g = g
        n = g.number_of_nodes()
        self.alive = np.ones(n, bool) if alive is None else alive
        live = g.subgraph(np.flatnonzero(self.alive)).copy()
        if base is None or reembed:
            # embed the largest live component (relabelled), keep coordinates per node
            comp = max(nx.connected_components(live), key=len) if live.number_of_nodes() else set()
            sub = nx.convert_node_labels_to_integers(
                live.subgraph(comp).copy(), label_attribute="o"
            )
            adj = from_networkx(sub).adj
            c = sarkar_nd_coords(adj, dim=3, seed=42, adaptive=True)
            self.X = np.zeros((n, 3))
            for i in sub.nodes:
                self.X[sub.nodes[i]["o"]] = c[i]
            root_sub = _approx_center(adj)
            self.root = sub.nodes[root_sub]["o"]
            children, parent, order = _bfs_tree(adj, root_sub)
            self.parent = {
                sub.nodes[v]["o"]: (None if parent[v] is None else sub.nodes[parent[v]]["o"])
                for v in order
            }
            self.embedded = np.zeros(n, bool)
            self.embedded[[sub.nodes[i]["o"] for i in sub.nodes]] = True
        else:  # failures without repair: old coordinates and old tree
            self.X, self.root, self.parent = base.X, base.root, base.parent
            self.embedded = base.embedded & self.alive
        self.den = 1.0 - (self.X**2).sum(1)
        self.nbrs = {v: [u for u in g.neighbors(v) if self.alive[u]] for v in g.nodes}

    def reachable(self) -> np.ndarray:
        """Devices whose tree path to the root is fully alive."""
        n = self.g.number_of_nodes()
        ok = np.zeros(n, bool)
        for v in self.parent:
            if not self.alive[v]:
                continue
            u, good = v, True
            while u is not None:
                if not self.alive[u]:
                    good = False
                    break
                u = self.parent[u]
            ok[v] = good
        return ok

    def depth(self) -> np.ndarray:
        d = np.full(self.g.number_of_nodes(), -1)
        for v in self.parent:
            u, k = v, 0
            while self.parent[u] is not None:
                u, k = self.parent[u], k + 1
            d[v] = k
        return d

    def route(self, s: int, t: int) -> list[int] | None:
        """Strict greedy over live neighbours; None if it does not reach t."""
        if not (self.alive[s] and self.alive[t] and self.embedded[s] and self.embedded[t]):
            return None
        y = self.X[t]

        def key(v):
            return ((self.X[v] - y) ** 2).sum() / self.den[v]

        path = [s]
        while path[-1] != t:
            cur = path[-1]
            cand = [u for u in self.nbrs[cur] if self.embedded[u]]
            if not cand:
                return None
            best = min(cand, key=key)
            if key(best) >= key(cur):
                return None
            path.append(best)
        return path


def offsets(r: int) -> list[tuple[int, int]]:
    return [(dr, dc) for dr in range(-r, r + 1) for dc in range(-r, r + 1)]


# ---------------------------------------------------------------- masked agent


class DistObjectAgent(ObjectAgent):
    """ObjectAgent whose cross-position computations go through delivery masks.

    usable[p]   - device p is alive and reaches the global sums (else its patch is blank)
    win_A[p, q] - patch-type info from q reaches p inside the object window
    shift_M[j]  - (g, g) map: lit info at p-d reaches p, for shift offset j
    With all masks on, every output equals ObjectAgent's (see `self_test`)."""

    usable = None
    win_A = None
    shift_M = None

    def _patches(self, frame):
        P = np.array(super()._patches(frame))
        if self.usable is not None:
            P[~self.usable] = 0.0  # blank: never lit, never learns
        return P

    def _window_counts(self, Bp):
        if self.win_A is None:
            return super()._window_counts(Bp)
        n = Bp.shape[0]
        return (Bp.reshape(n, -1) @ self.win_A.T).reshape(n, G, G)

    def _learn_shift(self, B):
        if self.shift_M is None:
            return super()._learn_shift(B)
        if self.B_prev is None or self.prev_action is None:
            return
        n = self.n_feat_types()
        prev = self.B_prev[:n]
        idx = np.flatnonzero(prev.any(axis=(1, 2)))
        if idx.size == 0:
            return
        P, C = prev[idx], B[idx]
        cnt = P.sum(axis=(1, 2))
        ov = np.empty((idx.size, len(self.D)))
        for j, (dr, dc) in enumerate(self.D):
            ov[:, j] = (self._slide(P, dr, dc) * C * self.shift_M[j]).sum(axis=(1, 2)) / cnt
        K = self.K[self.prev_action]
        K[idx] += self.shift_lr * (ov - K[idx])


def window_matrix(sheet: Sheet | None, usable: np.ndarray, h: int = 3) -> np.ndarray:
    A = np.zeros((G * G, G * G))
    for p in range(G * G):
        if not usable[p]:
            continue
        r, c = divmod(p, G)
        for dr, dc in offsets(h):
            rr, cc = r + dr, c + dc
            if 0 <= rr < G and 0 <= cc < G:
                q = rr * G + cc
                if usable[q] and (q == p or sheet is None or sheet.route(q, p) is not None):
                    A[p, q] = 1.0
    return A


def shift_masks(sheet: Sheet | None, usable: np.ndarray, D: np.ndarray) -> np.ndarray:
    M = np.zeros((len(D), G, G))
    for j, (dr, dc) in enumerate(D):
        for p in range(G * G):
            r, c = divmod(p, G)
            rs, cs = r - dr, c - dc  # source of the info arriving at p
            if not (0 <= rs < G and 0 <= cs < G) or not usable[p]:
                continue
            q = rs * G + cs
            if usable[q] and (q == p or sheet is None or sheet.route(q, p) is not None):
                M[j, r, c] = 1.0
    return M


def make_agent(seed: int) -> DistObjectAgent:
    return DistObjectAgent(reflex=0.0, learn=True, pretrain=20_000, seed=seed, **AGENT_KW)


# ---------------------------------------------------------------- runs


def run_steps(agent, world, steps, t0_step, log, tag):
    frame, reward = world.frame_cache if hasattr(world, "frame_cache") else (world.reset(), 0.0)
    hits = arrived = eaten = food = 0
    for t in range(t0_step + 1, t0_step + steps + 1):
        a = agent.act(frame, reward)
        frame, reward, info = world.step(a)
        hits += info["hits"]
        arrived += info["arrived"]
        eaten += info["eaten"]
        food += info["food_arrived"]
        if t % WINDOW == 0:
            hr, fr = hits / max(arrived, 1), eaten / max(food, 1)
            log.append({"tag": tag, "step": t, "hit": hr, "food": fr, "score": fr - hr})
            print(
                f"  [{tag}] step {t:>6}  hit {hr:5.1%}  food {fr:5.1%}  score {fr - hr:+.3f}",
                flush=True,
            )
            hits = arrived = eaten = food = 0
    world.frame_cache = (frame, reward)


def kill_set(scenario: str, sheet: Sheet, rng) -> np.ndarray:
    n = G * G
    if scenario == "none":
        return np.zeros(0, int)
    if scenario.startswith("random"):
        return rng.choice(n, int(round(int(scenario[6:]) / 100 * n)), replace=False)
    rc = np.array([divmod(p, G) for p in range(n)])
    if scenario == "center4x4":
        return np.flatnonzero((rc[:, 0] >= 5) & (rc[:, 0] < 9) & (rc[:, 1] >= 5) & (rc[:, 1] < 9))
    if scenario == "left3cols":
        return np.flatnonzero(rc[:, 1] < 3)
    if scenario == "root5":  # the tree root and its hop-nearest devices, 5%
        d = nx.single_source_shortest_path_length(sheet.g, sheet.root)
        return np.array(sorted(d, key=lambda v: (d[v], v))[: int(round(0.05 * n))])
    raise ValueError(scenario)


def apply_failure(agent, g, base: Sheet, dead: np.ndarray, policy: str) -> dict:
    alive = np.ones(G * G, bool)
    alive[dead] = False
    repair = policy == "repair"
    sheet = Sheet(g, alive, reembed=True) if repair else Sheet(g, alive, base=base)
    usable = sheet.reachable() & alive
    agent.usable = usable
    agent.win_A = window_matrix(sheet, usable)
    agent.shift_M = shift_masks(sheet, usable, agent.D)
    # dead or cut-off devices lose their per-position outcome links
    for w in (agent.w_rew, agent.w_pain, agent.c_rew, agent.c_pain):
        w[:, ~usable.reshape(G, G)] = 0.0
    agent.F[:, ~usable.reshape(G, G)] = 0.0
    agent.F_hist = [f * usable.reshape(G, G)[None] for f in agent.F_hist]
    agent.VK = None  # recompute lookahead from masked value
    full_win = window_matrix(None, usable)
    return {
        "dead": int((~alive).sum()),
        "cut_off": int((alive & ~usable).sum()),
        "usable": int(usable.sum()),
        "window_links_lost": float(1 - agent.win_A.sum() / max(full_win.sum(), 1)),
    }


def self_test(seed: int) -> None:
    """Masks fully on must reproduce ObjectAgent exactly."""
    g, _ = eye_graph()
    sheet = Sheet(g)
    a, b = (
        ObjectAgent(reflex=0.0, learn=True, pretrain=2_000, seed=seed, **AGENT_KW),
        make_agent(seed),
    )
    b.pretrain = 2_000
    b.usable = np.ones(G * G, bool)
    b.win_A = window_matrix(sheet, b.usable)
    b.shift_M = shift_masks(sheet, b.usable, b.D)
    wa, wb = BallWorld(seed=seed, food_frac=0.5), BallWorld(seed=seed, food_frac=0.5)
    fa, ra = wa.reset(), 0.0
    fb, rb = wb.reset(), 0.0
    for _ in range(8_000):
        xa, xb = a.act(fa, ra), b.act(fb, rb)
        assert xa == xb
        fa, ra, _ = wa.step(xa)
        fb, rb, _ = wb.step(xb)
    assert np.allclose(a.K, b.K) and np.allclose(a.w_rew, b.w_rew) and np.allclose(a.O, b.O)
    print("self-test: masked agent identical to ObjectAgent over 8,000 steps")


# ---------------------------------------------------------------- cost model

HDR, FLOAT, ID = 32, 32, 8  # bits: packet header, one float, one type/position id


def multicast_tx(sheet: Sheet, src: int, targets: list[int]) -> tuple[int, int]:
    """Transmissions of one geocast from src to targets along greedy paths (split
    where next hops diverge), and the longest path in hops."""
    prefixes, longest = set(), 0
    for t in targets:
        path = sheet.route(src, t)
        assert path is not None
        longest = max(longest, len(path) - 1)
        for i in range(1, len(path)):
            prefixes.add(tuple(path[: i + 1]))
    return len(prefixes), longest


def region(p: int, h: int) -> list[int]:
    r, c = divmod(p, G)
    return [
        rr * G + cc
        for dr, dc in offsets(h)
        if (dr, dc) != (0, 0)
        for rr, cc in [(r + dr, c + dc)]
        if 0 <= rr < G and 0 <= cc < G
    ]


def cost_model(seed: int, steps: int = 2_000) -> None:
    g, _ = eye_graph()
    sheet = Sheet(g)
    depth = sheet.depth()
    n = G * G
    win = [multicast_tx(sheet, q, region(q, 3)) for q in range(n)]
    shf = [multicast_tx(sheet, q, region(q, 4)) for q in range(n)]
    children = {v: [] for v in range(n)}
    for v, par in sheet.parent.items():
        if par is not None:
            children[par].append(v)
    order = sorted(range(n), key=lambda v: -depth[v])  # leaves first
    with open(CKPT_DIR / f"seed{seed}.pkl", "rb") as fh:
        agent, world, _ = pickle.load(fh)
    frame, reward = world.frame_cache
    rows = []
    for _ in range(steps):
        a = agent.act(frame, reward)
        lp = np.unique(agent.lit_pos)  # positions with a lit patch
        op = np.unique(agent.lit_obj_pos)  # positions with a lit object
        # dictionary sync: per device, the patch / object types it adapted this frame
        pt = {int(p): set() for p in lp}
        for k, p in zip(agent.lit_types, agent.lit_pos, strict=True):
            pt[int(p)].add(int(k))
        ot = {int(p): set() for p in op}
        for o, p in zip(agent.lit_obj, agent.lit_obj_pos, strict=True):
            ot[int(p)].add(int(o))
        sync_bits, sync = 0.0, {}
        for kind, per, width in (
            ("patch", pt, agent.T.shape[1]),
            ("object", ot, agent.O.shape[1]),
            ("shift", ot, len(agent.D)),
        ):
            # all-reduce on the tree: each device sends its subtree's updated types
            # up (one row of `width` floats per type), the root broadcasts the merged
            # set down every tree edge
            sub = {v: set(per.get(v, ())) for v in range(n)}
            for v in order:  # leaves first
                par = sheet.parent[v]
                if par is not None:
                    if sub[v]:
                        sync_bits += HDR + len(sub[v]) * (ID + width * FLOAT)
                    sub[par] |= sub[v]
            k = len(sub[sheet.root])
            if k:
                sync_bits += (n - 1) * (HDR + k * (ID + width * FLOAT))
            sync[f"sync_{kind}_types"] = k
        win_tx = sum(win[q][0] for q in lp)
        shf_tx = sum(shf[q][0] for q in op)
        rows.append(
            {
                "lit_patch_positions": lp.size,
                "lit_object_positions": op.size,
                "window_tx": win_tx,
                "window_bits": win_tx * (HDR + 2 * ID),
                "shift_tx": shf_tx,
                "shift_bits": shf_tx * (HDR + 2 * ID),
                "reduce_tx": 2 * (n - 1),
                "reduce_bits": (n - 1) * (HDR + 10 * FLOAT) + (n - 1) * (HDR + 3 * FLOAT),
                "sync_bits": sync_bits,
                **sync,
                "latency_hops": (max((win[q][1] for q in lp), default=0) + 2 * int(depth.max())),
            }
        )
        frame, reward, _ = world.step(a)
    df = pd.DataFrame(rows)
    # lookahead refresh every `refresh` frames: `horizon` rounds in which every
    # position geocasts its value vector (one float per object type) to radius `reach`
    nobj = agent.n_obj
    vk_tx = agent.horizon * sum(shf[q][0] for q in range(n))
    df["vk_bits_per_frame"] = vk_tx * (HDR + ID + nobj * FLOAT) / agent.refresh
    df["total_bits"] = df[
        ["window_bits", "shift_bits", "reduce_bits", "sync_bits", "vk_bits_per_frame"]
    ].sum(1)
    df.to_csv(RESULTS_DIR / f"phase7j_cost_s{seed}.csv", index=False)
    print(
        f"sheet: {n} devices, {g.number_of_edges()} links, tree depth {depth.max()}, "
        f"object types {nobj}, patch types {agent.n_types}"
    )
    print(
        f"per-source geocast: window r3 tx mean {np.mean([w[0] for w in win]):.0f} "
        f"(max hops {max(w[1] for w in win)}), shift r4 tx mean "
        f"{np.mean([w[0] for w in shf]):.0f} (max hops {max(w[1] for w in shf)})"
    )
    print(df.describe().T[["mean", "50%", "max"]].round(1).to_string())


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    CKPT_DIR.mkdir(exist_ok=True)
    cmd = sys.argv[1]
    if cmd == "selftest":
        self_test(0)
        return
    if cmd == "merge":
        df = pd.concat(pd.read_csv(f) for f in sorted(RESULTS_DIR.glob("phase7j_fail_*.csv")))
        df.to_csv(RESULTS_DIR / "phase7j_failures.csv", index=False)
        late = df[df.step > FAIL_AT + 20_000]
        print(late.groupby(["scenario", "policy", "seed"]).score.mean().unstack().round(3))
        print(late.groupby(["scenario", "policy"]).score.mean().round(3))
        return
    seed = int(sys.argv[2])
    g, _ = eye_graph()
    base = Sheet(g)
    if cmd == "base":
        agent, world, log = make_agent(seed), BallWorld(seed=seed, food_frac=0.5), []
        t0 = time.perf_counter()
        run_steps(agent, world, FAIL_AT, 0, log, "train")
        with open(CKPT_DIR / f"seed{seed}.pkl", "wb") as fh:
            pickle.dump((agent, world, log), fh)
        print(f"checkpoint at {FAIL_AT} ({time.perf_counter() - t0:.0f}s)")
        return
    if cmd == "cost":
        cost_model(seed)
        return
    if cmd == "fail":
        scenario, policy = sys.argv[3], sys.argv[4]
        with open(CKPT_DIR / f"seed{seed}.pkl", "rb") as fh:
            agent, world, log0 = pickle.load(fh)
        agent, world = copy.deepcopy(agent), copy.deepcopy(world)
        dead = kill_set(scenario, base, np.random.default_rng(seed))
        info = apply_failure(agent, g, base, dead, policy)
        print(f"seed {seed} {scenario} / {policy}: {info}", flush=True)
        log = []
        run_steps(agent, world, STEPS - FAIL_AT, FAIL_AT, log, f"{scenario}/{policy}")
        rows = [
            {**r, "seed": seed, "scenario": scenario, "policy": policy, **info} for r in log0 + log
        ]
        pd.DataFrame(rows).to_csv(
            RESULTS_DIR / f"phase7j_fail_{scenario}_{policy}_s{seed}.csv", index=False
        )
        return
    raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
