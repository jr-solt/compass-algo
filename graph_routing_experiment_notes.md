# Graph Routing Experiment Notes

## Core Idea

Investigate whether shortest-path routing can be approximated or accelerated by embedding graph nodes into a coordinate space and performing local routing decisions rather than running a full shortest-path search such as Dijkstra for every query.

The concept evolved through several iterations:

---

### Initial Corridor Concept

- Draw a corridor between source node A and destination node F.
- Consider only nodes inside the corridor.
- If no path exists, widen the corridor.
- Continue until a valid path is found.

**Observation:** This acts as a search-space pruning heuristic. It may find a path quickly but does not guarantee the shortest path.

---

### Local Directional Routing

Assign coordinates to every node. Each node stores:

- Its coordinates `(x, z)`
- Its neighbors
- Direction/bearing to each neighbor

**Routing procedure:**

1. Calculate the direction from current node to destination.
2. Rank neighbors according to how closely they align with the destination direction.
3. Forward to the best candidate.
4. Repeat until destination is reached.

**Observation:** Similar to greedy routing. Very efficient when coordinates accurately reflect graph structure. Can become trapped in local minima.

---

### Backtracking Enhancement

Add memory to the packet. The packet stores:

- Visited nodes
- Previously attempted branches

**Procedure:**

1. Choose best neighbor according to heuristic.
2. If route becomes trapped:
   - Return to previous node.
   - Select next-best untried neighbor.
3. Continue until destination found or all options exhausted.

**Observation:** Eliminates local-minimum failure. Turns greedy routing into a heuristic search with backtracking. Completeness can be achieved if all alternatives are eventually explored.

---

### Coordinate Embedding Perspective

The central idea:

> Create coordinates that encode graph structure so routing can be performed through local geometric decisions.

Instead of computing shortest paths at query time:

- Perform preprocessing.
- Embed nodes into a geometric space.
- Route using coordinates and local information.

This shifts computational effort from query time to preprocessing time.

---

### Hyperbolic Routing Extension

Investigate hyperbolic embeddings rather than ordinary Euclidean coordinates.

**Motivation:**

- Many real networks expand exponentially.
- Hyperbolic geometry naturally represents hierarchical and network-like structures.

Each node receives:

- Hyperbolic coordinates
- Hyperbolic distance metric
- Hyperbolic angular position

**Routing heuristics:**

#### Distance-only

Forward to neighbor with smallest hyperbolic distance to destination.

#### Distance + Angle

Rank neighbors using:

```
score = α × distance_to_target + β × angular_error
```

Where:

- `distance_to_target` = hyperbolic distance to destination
- `angular_error` = deviation from direct bearing to destination

**Potential advantages:** Better local decision making, reduced backtracking, more stable routing in imperfect embeddings.

---

## Relationship to Existing Algorithms

The proposed approach shares concepts with:

- Dijkstra's Algorithm
- A* Search
- Greedy Routing
- Landmark Routing
- Graph Embeddings
- Hyperbolic Routing
- Force-Directed Graph Layouts

**Key distinction:** Rather than computing shortest paths from scratch for every query, the goal is to encode enough structural information into coordinates so that routing can be performed locally.

---

## Recommended Software Stack

### Development Environment

**Python 3.12+** — Primary language for experimentation.

- Excellent graph libraries
- Fast prototyping
- Strong scientific ecosystem

**Visual Studio Code** — Recommended IDE, with Python and Jupyter extensions.

---

## Graph Libraries

| Library | URL | Use When |
|---|---|---|
| **NetworkX** | https://networkx.org | Graph construction, Dijkstra baseline, prototyping |
| **igraph** | https://igraph.org/python | Graphs become large / NetworkX too slow |
| **graph-tool** | https://graph-tool.skewed.de | Very large graphs, performance benchmarking |

Start with NetworkX.

---

## Visualization

**PyVis** — https://pyvis.readthedocs.io

Interactive graph visualization for:

- Displaying node coordinates
- Visualizing routes
- Observing backtracking behavior
- Comparing routing strategies

---

## Real Road Networks

**OSMnx** — https://osmnx.readthedocs.io

Downloads real road networks from OpenStreetMap. Useful for testing on actual city road systems (e.g. Athens, London, New York).

---

## Hyperbolic Geometry Libraries

**Geoopt** — https://geoopt.readthedocs.io — Hyperbolic geometry, manifold optimization, embeddings.

**HyPLL** — https://hyperbolic-learning-library.readthedocs.io — Hyperbolic learning and embedding tools.

---

## Experimental Roadmap

### Phase 1 — Baseline

Build small weighted graphs. Implement:

- Dijkstra
- Greedy angle routing
- Greedy angle routing with backtracking

Measure path quality, nodes explored, and runtime.

### Phase 2 — Coordinate Embeddings

Generate coordinate embeddings using graph layouts (spring layout, Kamada-Kawai). Test whether geometric routing improves.

### Phase 3 — Real Road Networks

Run experiments on real road networks via OSMnx. Evaluate route quality, search efficiency, and backtracking frequency.

### Phase 4 — Hyperbolic Embeddings

Compare:

- Dijkstra
- A*
- Greedy hyperbolic routing
- Hyperbolic routing with angle
- Hyperbolic routing with angle + backtracking

**Metrics:** Path optimality, nodes explored, runtime, success rate.

---

## Primary Research Question

> Can a coordinate-based routing scheme using local geometric decisions, augmented by backtracking and potentially hyperbolic embeddings, find near-optimal routes while exploring significantly fewer nodes than traditional shortest-path algorithms on realistic road networks?

---

## Stack Decisions (Finalized 2026-06-10)

These supersede the "Recommended Software Stack" section above where they differ.

**Environment:** uv-managed project on Windows, Python pinned to 3.13 (`.python-version`). No conda, no WSL.

**Runtime dependencies:** networkx, numpy, scipy, pandas, matplotlib, osmnx, pyvis. Dev: pytest, ruff, jupyter, ipykernel.

**Dropped from the original recommendation:**

- **graph-tool** — does not install on Windows at all (no pip wheels; conda packages are Linux/macOS only).
- **igraph** — deferred indefinitely. All routers are pure-Python loops over neighbors, so a C graph core doesn't speed them up; revisit only if city graphs become too slow to load or hold in memory.
- **Geoopt / HyPLL** — both require PyTorch (~2.5 GB) for what routing actually needs: a Poincaré-disk distance formula and a bearing formula (~50 lines of NumPy) plus constructive embeddings (Sarkar's spanning-tree construction). Geoopt re-enters only if optimization-based embeddings prove necessary in Phase 4.
- **PyVis as primary viz** — demoted to optional toy-graph inspector for Phase 1–2; it renders via vis.js and becomes unusable beyond a few thousand edges. Matplotlib (plus `osmnx.plot`) handles road networks, route overlays, Poincaré-disk figures, and metric charts.

**Methodology baked into the stack:**

- All algorithms (Dijkstra, A*, greedy, greedy+backtracking, hyperbolic variants) are implemented in-repo over one shared adjacency-dict substrate (`src/compass/graph.py`), so **nodes explored** — the primary metric — is implementation-independent. Wall time is secondary. networkx's Dijkstra is used only as a correctness oracle in tests, never as a benchmark.
- Road networks are downloaded **once** via `experiments/fetch_data.py`, simplified, and frozen as GraphML in `data/` (gitignored). Experiments load only frozen files, so results stay reproducible as OpenStreetMap changes.
- Experiment scripts take a fixed random seed; results go to `results/` as CSV (one row per query × algorithm), analyzed with pandas. Notebooks only read results and make figures.

**Layout:** `src/compass/{graph.py, routing/, geometry/, embedding/, metrics.py}`, `experiments/`, `notebooks/`, `tests/`, `data/`, `results/`.

---

## Clock Routing Concept (added 2026-06-10)

Idea: each node carries a clock face; 12 o'clock anchored north, degrees from 12
encode distance (0 deg = arrived, 180 deg = y, the largest conceivable distance).
Neighbors are ranked by clock position toward the destination.

**Resolution after discussion.** The dial as defined is a pure distance gauge:
position on it is determined by distance alone, so direction drops out, and any
monotone calibration (linear, log) preserves rankings — pure dial routing is
exactly greedy distance routing. What survives as the clock's real content is a
**unit system**: putting remaining distance (dial degrees) and direction error
(bearing degrees) into the same currency so they can be blended:

    score = alpha * dial(distance_to_target) + beta * direction_error    [degrees + degrees]

alpha/beta then have a graph-independent meaning. Implemented as
`clock_score(alpha, beta, y, scale)` in `src/compass/routing/clock.py`, with y
calibrated by `approx_diameter` (graph space) or `coords_diameter` (embedding
space), and linear/log dial scales. Corners recover angle-only (alpha=0) and
distance-only (beta=0) exactly (tested).

**Measured:** the blend is a modest win on true coordinates (stretch 1.10 at
w=0.25-0.75 vs 1.13/1.11 at the corners) and no win on Kamada-Kawai coordinates
(dial-only is best when embedding distance is a near-perfect graph-distance
proxy). Log and linear dials are indistinguishable at unit scale (log1p is
near-linear there); the log dial remains untested at scales where it could
matter (city graphs, hyperbolic). If Phase 3 also shows no blend effect, record
it as a negative result.

---

## Progress Log & Findings (2026-06-10)

### Implemented

- Shared substrate (`graph.py`): adjacency dicts + coords; `toy_geometric_graph`
  (seeded, connected, weights = Euclidean distances).
- Routers (all return `RouteResult(path, cost, nodes_explored, success, backtracks)`):
  Dijkstra (oracle-tested vs networkx), A* (coordinate heuristic), greedy
  (pluggable scoring: angle / distance / blended / clock), greedy+backtracking
  (score-ordered DFS, complete).
- Embeddings (`embedding/layouts.py`): Kamada-Kawai (distance-respecting),
  spring (topology-only; weights deliberately ignored — spring treats weight as
  attraction strength, inverse of distance semantics).
- 31 passing tests incl. trap-graph local-minimum case; experiments write CSVs
  to `results/`.

### Findings (toy graphs: random geometric, n=60-100, 3 seeds x 200 queries)

**Phase 1 baseline (sparse, n=100, r=0.15, true coords):**

| algorithm | success | explored | stretch |
|---|---|---|---|
| Dijkstra | 100% | 46.0 | 1.00 |
| A* | 100% | 15.7 | 1.00 |
| greedy (distance) | 89.3% | 7.7 | 1.13 |
| greedy+backtrack | 100% | 9.7 | 1.20 |

- Greedy fails ~11-13% on sparse graphs (structural dead ends); no scoring
  blend fixes that — only backtracking does (scoring buys quality, memory buys
  completeness).
- Angle-only scoring zigzags (stretch up to 1.6 on long queries); distance and
  blended scoring tame it.

**Phase 2 headline — manufactured coordinates beat ground truth:**

| coords (sparse graphs) | greedy success | stretch | explored |
|---|---|---|---|
| Kamada-Kawai | **99.7%** | **1.07** | 7.3 |
| true positions | 89.3% | 1.13 | 7.7 |
| spring (topology-only) | 81.7% | 1.41 | 10.5 |

KK optimizes embedding distance to match shortest-path distance — the quantity
routing needs — so it cannot "lie about reachability" the way physical
positions can. Direct evidence for the core thesis. The effect also transfers
to A*: the KK heuristic settles 10.5 nodes vs 15.7 with true coordinates —
better coordinates speed up every consumer, not just greedy.

### Honest assessment (recorded 2026-06-10)

1. **Scale risk:** all results are n=60-100. Dijkstra exploring 46 nodes is not
   a problem worth solving; nothing is proven until Phase 3 scale.
2. **The headline depends on an embedding that doesn't scale.** KK needs
   all-pairs shortest paths. Phase 3 must use landmark/pivot MDS; if the KK
   effect is fragile to that approximation, the best finding evaporates.
   Biggest single risk.
3. **Friendly test bed:** random geometric graphs are built from geometry —
   the easiest case for geometric routing. Road networks should transfer
   (planar, geometric); non-geometric networks are untested.
4. **Phase 4 mismatch:** hyperbolic embeddings pay off on hierarchical,
   exponentially-expanding networks; road networks are nearly flat planar
   grids — close to the worst case. **Roadmap amendment: add scale-free
   graphs (e.g. Barabasi-Albert) to Phase 4** so hyperbolic routing is tested
   where it can plausibly win.
5. **A* reframes the claim:** "4-8x fewer nodes than Dijkstra" is really
   "~30% fewer than A* for ~7% worse routes." Real, but tighter. Production
   route planners (contraction hierarchies) are not the competition; the
   defensible framing is scientific (how much routing information can
   coordinates carry?) plus the protocol angle (greedy+backtrack needs only
   packet-local state; A*/Dijkstra need a global queue).
6. Statistical rigor is informal so far (3 seeds x 200 queries, no CIs); add
   intervals when results start to matter.

### Roadmap status

- Phase 1 (baseline): **done**. Phase 2 (layout embeddings): **done**.
- Phase 3 (real roads): **done — negative results, see below.**
- Phase 4 amended: hyperbolic (NumPy Poincare math + Sarkar construction) on
  road networks **and scale-free graphs**.

### Phase 3 results (2026-06-10) — Athens, 8,343-node SCC, 300 queries

Frozen via `fetch_data.py` (point query, 3 km radius); directed largest SCC,
projected coords in meters; landmark MDS preprocessing 0.2s (k=16) / 0.9s (k=64).

| algorithm | success | explored | stretch | backtracks | ms |
|---|---|---|---|---|---|
| Dijkstra | 100% | 4119 | 1.00 | 0 | 4.8 |
| A* (true coords) | 100% | 983 | 1.00 | 0 | 5.1 |
| greedy-dial (true) | 22.3% | 41 | 1.27 | 0 | 0.3 |
| backtrack-dial (true) | 100% | 194 | 2.11 | 61.4 | 1.5 |
| greedy-dial (lmds16) | 2.7% | 24 | — | 0 | 0.1 |
| backtrack-dial (lmds16) | 100% | 1325 | 6.93 | 924 | 10.5 |
| greedy-dial (lmds64) | 3.0% | 25 | — | 0 | 0.2 |
| backtrack-dial (lmds64) | 100% | 1415 | 6.85 | 989 | 10.5 |
| greedy-blend lin / log (true) | 25.7% / 26.0% | 43 | 1.22/1.23 | 0 | 0.5 |

**Findings:**

1. **Pure greedy collapses on real roads: 22% success on true coordinates**
   (vs ~89% on sparse toys). One-way streets and irregular topology create
   local minima everywhere. Backtracking still rescues to 100% but at
   stretch 2.11 — not near-optimal.
2. **The KK effect did NOT survive landmark approximation — it inverted.**
   LMDS coordinates (2.7-3% greedy success, stretch ~6.9 after backtracking)
   are far *worse* than raw geometry. Likely cause: LMDS fits global shape
   from k distance columns but scrambles *local* neighborhoods, and greedy
   routing lives or dies on local monotonicity. KK's toy-graph win came from
   optimizing all pairwise distances including local ones — exactly the part
   the approximation discards. Risk #2 of the honest assessment realized.
3. **Clock blend + log dial: confirmed negative result at scale.** Blend
   lifts success 22.3% -> 26%, log == linear (1.22 vs 1.23). Recorded as
   agreed.
4. **A* on raw coordinates is the standout: optimal, 4x less exploration
   than Dijkstra, zero preprocessing.** On planar road networks with honest
   geometry, the straight-line heuristic is simply hard to beat.

**Open directions for reassessment:** local-stress refinement on top of LMDS
(fix neighborhoods, keep scalability); higher-dimensional embeddings (local
fidelity is much easier in 4-8D; distance routing generalizes, bearings
don't); hybrid greedy-with-A*-fallback; hyperbolic on scale-free graphs
(Phase 4) where geometry-vs-hierarchy actually differs.
