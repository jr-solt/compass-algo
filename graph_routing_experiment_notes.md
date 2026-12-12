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

### Phase 3b: clock coordinates (2026-06-11) - Athens, same 300 queries

User-proposed coordinate generator, tailor-made for the clock/compass model
(`src/compass/embedding/clock_coords.py`, `experiments/phase3b_clock.py`):

- **Information model: strictly local.** Each node senses only the compass
  bearing to its neighbors (a clock reading); no edge lengths, no global
  positions. Reverse traversal is free (bearing +/- 180), and "do not return
  to the previous node unless backtracking" is the existing visited-set.
- **Construction: one BFS pass, O(V+E).** Random root at (0,0); each newly
  reached neighbor placed at parent + unit step in the sensed bearing.
  First placement wins. 0.03s on Athens vs 0.2-0.9s LMDS - 30x cheaper, and
  the only generator here that needs no shortest-path computations at all.
- Where edge lengths are uniform this reproduces the true map exactly up to
  scale (verified by test on a grid). Where they vary, loops fail to close
  and positions drift ("cluttering", anticipated; multi-D untangling is the
  planned follow-up).

| algorithm | success | explored | stretch | backtracks | ms |
|---|---|---|---|---|---|
| greedy-angle (true) | 25.7% | 43 | 1.23 | 0 | 0.2 |
| backtrack-angle (true) | 100% | 188 | 1.81 | 76.5 | 1.2 |
| greedy-angle (clock, 3 roots) | 6.3-9.7% | 31-34 | 1.24-1.50 | 0 | 0.2 |
| backtrack-angle (clock, 3 roots) | 100% | 452-731 | 3.33-6.44 | 260-442 | 3-5 |
| greedy-dial (clock, 3 roots) | 6.0-9.3% | 28-32 | 1.26-1.61 | 0 | 0.2 |
| backtrack-dial (clock, 3 roots) | 100% | 527-703 | 3.49-5.06 | 293-408 | 4-5 |

(true-coords dial baselines repeat phase3 exactly; full data in
`results/phase3b_clock.csv`)

**Findings:**

1. **Clock coords beat LMDS roughly 3x on every axis** (6-10% vs 2.7-3%
   greedy success; backtrack stretch 3.3-6.4 vs ~6.9; ~500-700 vs ~1400
   explored) at 1/30th the preprocessing. The local-information,
   linear-time approach is strictly better than the global-approximation
   approach for this consumer.
2. **But still 3x below true coordinates** (6-10% vs 25.7%), and root
   choice matters (r0 vs r1: backtrack stretch 3.3 vs 6.4).
3. **Drift diagnosis inverted expectations** (`diag_clock_drift.py`):
   bearing-to-target error is *smallest for far targets* (median 2.3 deg,
   farthest quartile) and *largest for near ones* (median 8.8, 90th pct
   33.7, nearest quartile); adjacent-pair bearings are exact (tree edges by
   construction). Loop-closure residual is roughly constant in absolute
   terms, so its angular effect scales as 1/distance: clock coords give
   near-perfect long-haul direction but a noisy endgame, and greedy dies in
   the endgame (arrival requires resolving individual streets). Mirror image
   of LMDS, which had the global shape and scrambled neighborhoods - clock
   has exact local structure and noisy mid-range placement.
4. **New baseline finding: angle score beats the dial on real roads.**
   On true coords: 25.7% vs 22.3% greedy success and backtrack stretch
   1.81 vs 2.11, matching the blend numbers from phase 3. The user's
   protocol rule ("directionally closest wins, NOT shortest") is the right
   score on road networks; pure remaining-distance is the weaker consumer.

**Implication for the reassessment:** the two failures are complementary -
LMDS lacks local fidelity, clock coords lack global consistency at short
range. The natural hybrid: clock-BFS as O(V+E) initialization, then local
stress refinement (or landmark anchoring) to close loops; and/or the
already-planned move to more dimensions to untangle the cluttering.

### Phase 3b corrected (2026-06-11): the dial reading is the spec

**Interpretation correction.** The section above implemented the clock as
compass *bearings* - my reading, not the spec. Per the user: **degrees in
the graph are real-world distance** (0 deg = zero, 180 deg = y = largest
distance between two connected nodes, i.e. the longest edge); geographic
direction is deliberately ignored and reserved as *extra dimensions for
Phase 4*. Implemented as `clock_dial_coords` (`cdial`): same one-pass BFS
and unit steps, but each step's direction is the edge's distance-dial
angle measured clockwise from 12 o'clock. Notable: it needs **edge weights
only - no geometry at all**, the only such generator in the project. The
bearing version stays as the comparison variant (`cbear`).

Athens, same 300 queries, 3 roots, linear and log dials
(`results/phase3b_clock.csv`):

| coords | greedy success | backtrack stretch | backtrack explored |
|---|---|---|---|
| true | 22.3-25.7% | 1.81-2.11 | ~190 |
| cbear (bearing variant) | 6.0-9.7% | 3.3-6.4 | 452-731 |
| lmds16/64 (phase 3) | 2.7-3.0% | ~6.9 | ~1,400 |
| **cdial linear** | **0.3-2.0%** | **18-21** | **2,310-2,715** |
| **cdial log** | **0.7-1.7%** | **17-20** | **2,548-2,775** |

**Findings (negative result, recorded as agreed):**

1. **Distance-dial coordinates carry almost no routing information in 2D:**
   worst of every embedding tested - below LMDS on all axes. Greedy is
   near-blind (~1%), and backtracking degenerates toward exhaustive search
   (~2,600 of 8,343 nodes explored, stretch ~19).
2. **Calibration was a symptom, not the cause.** Diagnostic
   (`diag_dial_spread.py`): median street 55 m vs y = 1,025 m puts half of
   all edges under 10 deg on the dial, every step points near 12 o'clock,
   and the embedding collapses to a 20:1 ribbon. But the log dial (median
   edge swings to ~104 deg) spreads the ribbon and routing does not improve
   (0.7-1.7%). The deeper issue: a node's position is the *signature of the
   edge-length sequence* along its BFS-tree path. Graph-adjacent nodes
   reached by different branches get unrelated signatures, and unrelated
   nodes get similar ones - embedding distance/direction does not encode
   graph proximity, which is the one thing greedy consumes.
3. **In 1-2D the dial discards both signals.** The bearing variant at least
   preserves direction (6-10%); true coords preserve both (22-26%). The
   concept's stated escape hatch - *more dimensions* - is exactly where
   this is headed for Phase 4: dial-as-radial-coordinate plus bearings as
   extra dimensions, rather than dial-as-the-only-geometry.

### Phase 3c (2026-06-11): 4D hybrid - geography + dial at 50/50

Per spec: each node carries its geographic position (projected lon/lat,
meters) AND its clock-dial position, stacked into 4D
(`compass.embedding.compose.stack_coords`). Each block is centered and
normalized to unit RMS spread - "normalized for the size of the map" - so
with equal weights, geographic direction and dial "direction" count 50/50
in the vector-angle comparison. `angle_score` was generalized to any
dimension (angle between step vector and target vector; provably equal to
the bearing formulation in 2D, tested). Athens, same 300 tuning queries
(`results/phase3c_hybrid.csv`), then 2,000 fresh seed-43 queries for
confirmation (`confirm_hyb90.py`, `confirm_hyb75_backtrack.py`).

Dose-response (greedy-angle success, tuning queries):

| geo:dial weight | greedy success | backtrack explored / stretch / retreats |
|---|---|---|
| 100:0 (pure geo) | 25.7% | 188 / 1.81 / 76 |
| 90:10 | 28.7% | 226 / 1.89 / 107 |
| 75:25 | 19.7% | 170 / 1.95 / 47 |
| 50:50 (spec) | 5.7-7.0% | 353-573 / 3.3-4.3 / 168-292 |
| 50:50 log dial | 7.7% | 348 / 3.60 / 167 |

**Findings (negative result, confirmed with statistical rigor):**

1. **At 50/50 the dial drowns the geography:** success collapses 25.7% ->
   ~6%, backtracking costs 2-3x more. The dial block is (per phase 3b) a
   near-noise channel in 2D; equal weighting gives noise half the vote.
2. **The 90:10 "win" (28.7% vs 25.7%) was selection noise.** McNemar on
   the paired tuning queries: p = 0.093; on 2,000 fresh queries it
   vanished - 21.6% vs 21.4%, p = 0.82-0.87 across all three dial roots.
3. **The 75:25 backtracking gain did not replicate either:** root-
   dependent (r0 mean improved 247 vs 267 explored; r1/r2 worse at
   339/332), and the sign test shows the typical query got *worse*
   (1,162 of 2,000 explored more vs 682 fewer, p < 1e-4) - the better
   mean came from a few avoided blowups, not a consistent effect.
4. **Method note, recorded as project practice:** weights chosen on the
   tuning set must be confirmed on fresh queries; the first +3pp
   "improvement" of the session did not survive that. This is the CI/rigor
   debt from the honest assessment coming due - paired tests (McNemar /
   sign) on shared query sets are now the standard.

**Verdict on the clock-dial channel after 3b + 3c:** in low dimensions the
dial carries almost no routing signal on road networks, alone or blended
at any tested dose. Surviving ideas: the one-pass BFS construction itself
(cheap, local), the stacking machinery (`stack_coords` + n-D
`angle_score`, ready for Phase 4 hyperbolic / multi-channel embeddings),
and the angle-beats-dial-score finding on true coordinates.

### Phase 4 (2026-06-11): scale-free graphs - hyperbolic embeddings win

Domain rationale: scale-free graphs have no raw coordinates, so there is
no geometric competitor (A* has nothing admissible) and embeddings are
the only local-routing option. Their tree-like, exponentially-growing
structure is negatively curved - hyperbolic, not planar.

New machinery: `geometry/hyperbolic.py` (Poincare-disk distance, NumPy
only), `embedding/sarkar.py` (Sarkar/Kleinberg combinatorial construction:
BFS spanning tree from the approximate graph center, children spread at
equal angles, fixed hyperbolic edge length tau = 30/depth to spend the
double-precision radius budget), `hyperbolic_distance_score`,
`graph.hyperbolic_geometric_graph` (Krioukov PSO model with ground-truth
hyperbolic coordinates; R calibrated by bisection). Tier-1 sanity is a
*theorem test*: greedy delivery is 100% on stars, balanced and random
trees - passes exactly.

Graphs: BA m=2 (1k, 8k), Holme-Kim m=2 p=0.3 (1k, 8k), PSO n=1806
(gamma 2.5, mean degree 6.5). 300 queries each, seed 42, hop metric.
KK at 1k only (42-48s; all-pairs). Results: `results/phase4_scalefree.csv`.

| graph | embedding | greedy success | explored | stretch | Dijkstra explored |
|---|---|---|---|---|---|
| ba1k | **sarkar** | **99.7%** | **7** | 1.48 | 501 |
| ba1k | kk | 56.7% | 26 | 3.92 | |
| ba1k | lmds16 | 44.0% | 26 | 4.65 | |
| hk1k | **sarkar** | **96.0%** | **6** | 1.20 | 481 |
| ba8k | **sarkar** | 79.7% | 22 | 3.17 | 3,850 |
| ba8k | backtrack/sarkar | 100% | 41 | 7.74 | |
| hk8k | **sarkar** | 70.7% | 15 | 2.23 | 4,080 |
| pso2k | **truth-hyp** | **100%** | **5** | **1.00** | 926 |
| pso2k | **sarkar** | **98.3%** | **5** | 1.14 | |
| pso2k | lmds16 | 13.3% | 13 | 3.19 | |
| (all) | cdial control | 2-17% | - | - | |

**Findings:**

1. **The thesis lands: manufactured coordinates route scale-free graphs
   almost perfectly.** Sarkar greedy: 99.7% success exploring **7 nodes
   vs Dijkstra's 501** (70x) on ba1k; 96% on clustered hk1k. No search,
   no global state - pure local protocol.
2. **The PSO result meets the literature bar** (Boguna-Papadopoulos-
   Krioukov 2010: ~97% success, stretch ~1.1 on the Internet AS graph):
   ground-truth hyperbolic coords give 100% / stretch 1.00; Sarkar
   manufactured from topology alone gives 98.3% / 1.14, exploring 5 nodes
   vs Dijkstra's 926 (185x).
3. **Geometry must match topology - the full inversion is now on record.**
   KK, the Phase 2 toy champion, collapses to 43-57% on scale-free graphs
   while Sarkar hits 96-99.7%; on planar roads Euclidean won and (per
   phase 3) graph-distance embeddings failed. Neither geometry is
   universally better; curvature has to match the network.
4. **Known limit reproduced: precision-bounded scale degradation.** At 8k
   nodes greedy drops to 70-80% because tau = 30/depth shrinks (deeper
   trees -> shorter edges -> crowded children; Sala et al. 2018 tradeoff).
   Backtracking still delivers 100% at ~40 nodes explored (~100x less
   than Dijkstra) though with stretch ~7. Fixes if pursued: local
   refinement of the tree embedding, higher precision, or 4D+ hyperbolic.
5. **Dial control at 2-17% confirms the win is the embedding, not the
   router.** And the clock concept's vindication: hyperbolic coordinates
   ARE (radius, angle) - a popularity dial plus a similarity angle. The
   structure the dial was missing in 2D Euclidean space is exactly what
   hyperbolic geometry provides natively.

No parameters were tuned on the evaluation queries (tau and root come
from the precision argument), so no fresh-query confirmation was needed.

**Open directions:** Sarkar on Athens (symmetric check of finding 3);
weighted Sarkar for non-hop metrics; embedding refinement to push the 8k
success back toward 1k levels; notebook 04.

### Phase 4b (2026-06-11): Sarkar on Athens - the symmetric check

Prediction recorded in notebook 04 before running: the scale-free champion
should lose on planar roads. Same 300 seed-42 queries as phase3_roads.csv
(`experiments/phase4b_athens_sarkar.py`, `results/phase4b_athens_sarkar.csv`):

| algorithm | success | explored | stretch | backtracks |
|---|---|---|---|---|
| greedy/sarkar | **3.0%** | 23 | 1.58 | 0 |
| backtrack/sarkar | 100% | 1,981 | 13.74 | 1,229 |
| greedy-angle/true (ref) | 25.7% | 43 | 1.23 | 0 |
| astar/true (ref) | 100% | 983 | 1.00 | 0 |

Confirmed, emphatically: 3.0% greedy - LMDS territory (2.7-3%), with
backtracking degenerating toward exhaustive search. Two compounding causes,
both measured:

1. **Depth kills tau.** The Athens BFS tree from the approximate center is
   **76 levels deep** (planar graphs: depth ~ sqrt n), so tau = 30/76 =
   0.40 vs 3.7-7.5 on the scale-free graphs. At that edge length sibling
   subtrees crowd and greedy monotonicity collapses.
2. **One-way streets break the tree-delivery guarantee outright:**
   **9,830 of 16,938 directed edges (58%) are non-reciprocal**, so a BFS
   tree edge often cannot be walked back - Kleinberg's argument (every
   node's tree-neighbor toward the target is reachable and closer) simply
   does not hold on a directed road graph.

The 2x2 is now complete and clean (same router, same protocol throughout):

|  | planar roads | scale-free |
|---|---|---|
| Euclidean coords | **25.7%** (true geometry) | 44-57% (KK/LMDS) |
| hyperbolic coords | 3.0% (Sarkar) | **96-99.7%** (Sarkar) |

Geometry-topology match is the whole story. Each geometry wins exactly
where the network's curvature matches it and collapses in the other
domain. A* on raw coordinates remains the road champion; greedy on Sarkar
remains the scale-free champion.

## Phase 5: bidirectional greedy - two-way routing pays everywhere

**Question (user):** can we run two-way routing, source->target and target->source?

**Design.** Two independent greedy walkers in alternation: forward on `adj`,
backward on the *reversed* adjacency (`radj[v][u] = adj[u][v]`), so every edge the
backward walker uses is a real forward edge read backwards and the stitched route is
always traversable - this is what makes two-way routing legal on directed graphs
(Athens: 58% one-way edges). Success the moment one walker steps onto any node the
other has visited; arrival is a special case of meeting (the target is the backward
walker's first visited node). Each walker keeps its own visited set; overlap is the
success condition, not a collision. Still protocol-legal: packet-local state only,
no global queue. Implementation: `src/compass/routing/bidirectional.py`
(`greedy_bidirectional`, `reverse_adjacency`), 6 tests incl. directed stitching
validity. Per-query dominance is a theorem: the forward walker follows exactly the
unidirectional trajectory, so any uni success is a bi success.

**Results** (`experiments/phase5_bidirectional.py` -> `results/phase5_bidirectional.csv`;
same seed-42 query sets as Phases 3/4; McNemar exact in
`experiments/diag_phase5_mcnemar.py`):

| graph | embedding | greedy | bi | explored (uni->bi) | stretch (uni->bi) | rescued/lost | p |
|---|---|---|---|---|---|---|---|
| athens | angle/true | 25.7% | **45.0%** | 43 -> 73 | 1.23 -> 1.19 | 58/0 | 7e-18 |
| athens | sarkar | 3.0% | 5.0% | 23 -> 49 | 1.58 -> 1.40 | 6/0 | 0.03 |
| ba1k | sarkar | 99.7% | **100%** | 7 -> 7 | 1.48 -> 1.18 | 1/0 | n.s. |
| hk1k | sarkar | 96.0% | **100%** | 6 -> 7 | 1.20 -> 1.12 | 12/0 | 5e-4 |
| ba8k | sarkar | 79.7% | **99.7%** | 22 -> 16 | 3.17 -> 2.06 | 60/0 | 2e-18 |
| hk8k | sarkar | 70.7% | **93.7%** | 15 -> 16 | 2.23 -> 1.79 | 69/0 | 3e-21 |
| pso2k | sarkar | 98.3% | **100%** | 5 -> 6 | 1.14 -> 1.07 | 5/0 | 0.06 |
| pso2k | truth | 100% | 100% | 5 -> 5 | 1.00 -> 1.00 | - | - |

**Findings.**

1. **Zero queries lost on any graph** - the dominance theorem observed. Every cell
   improves or ties on success, exploration stays within ~2x (often less), and
   stretch *drops* everywhere because meeting in the middle removes terminal
   wandering.
2. **The 8k precision ceiling is half-erased without touching the embedding:**
   ba8k 79.7 -> 99.7%, hk8k 70.7 -> 93.7%. Crowding-induced local minima are
   direction-dependent, so the second walker routes around most of them. ba8k now
   explores *fewer* nodes than unidirectional (16 vs 22): meeting ends queries that
   greedy used to wander through.
3. **Athens angle/true 25.7 -> 45.0%**, almost exactly the independent-failures
   prediction (1 - 0.743^2 = 44.8%). One-way-street traps are direction-specific,
   as hypothesized in Phase 4b.
4. **Athens sarkar stays dead (5%)**: bidirectionality cannot repair an embedding
   whose geometry contradicts the topology - both walkers consult the same broken map.
   Consistent with the 2x2: the fix for Athens/sarkar is geometry, not protocol.
5. Where the embedding is already near-perfect (pso2k truth) bidirectional is a
   no-op, as it should be.

**Status:** bidirectional greedy is now the default protocol recommendation on top of
any embedding; it is free of tuned parameters (nothing to confirm on fresh queries
beyond the paired tests above, which compare two fixed protocols on the same queries).
Next open item: d-dimensional Sarkar (spherical child placement) to attack the
remaining crowding directly, then combine with bidirectional.

## Phase 5b: the two-pass 3D clock - well-posed at last, and still negative

**Spec (user):** revisit the clock with a two-pass construction in 3D. Pass 1: every
node records each incident edge's distance-angle (log dial) *and* its physical
direction. Pass 2: place (x, y, z) to accommodate both - xz is the literal compass
map (x grows east, z grows north), and the step angle in the xy plane encodes the
edge's length.

**Why this version is geometrically well-posed where the 2D dial was not.** The dial
enters the xy plane as a slope, dy/dx = tan(dial), and tan has period 180 deg - so
both endpoints of an edge agree on the same linear equation
`y_v - y_u = (x_v - x_u) * tan(dial(w))` and the reversal contradiction cancels.
Pass 2 decouples: the bearing constraints on xz are solved *exactly* by the true map
(directions fix every edge, cycle closure pins the lengths), and y is a sparse
least-squares solve over one equation per edge - exact on trees, residual distributed
across cycles. Implementation: `src/compass/embedding/clock3d.py` (`clock3d_coords`,
log dial, tan clipped at +-20 near the 90-deg pole), 4 tests incl. exact tree fit and
reversal consistency. Known spec limits: north-south edges (dx ~ 0) cannot express
their dial; tan makes the encoding non-monotone in length (0 at both dial 0 and 180).

**Results** (`experiments/phase5b_clock3d.py` -> `results/phase5b_clock3d.csv`;
same 300 seed-42 Athens queries; c3d-raw = native least-squares fit,
c3d-bal = y rescaled to geographic RMS, the Phase 3c 50/50 convention):

| algorithm | success | explored | stretch |
|---|---|---|---|
| greedy/true2d (control) | 25.7% | 43 | 1.23 |
| bi/true2d (control) | **45.0%** | 73 | 1.19 |
| greedy/c3d-raw | 11.0% | 34 | 1.45 |
| bi/c3d-raw | 23.0% | 62 | 1.42 |
| greedy/c3d-bal | 15.3% | 37 | 1.48 |
| bi/c3d-bal | 26.3% | 65 | 1.41 |

McNemar exact, paired on the same queries: every dial variant loses to its plain-2D
control - greedy gained 14 / lost 45-58 (p <= 6.5e-5), bidirectional gained 15 /
lost 71-81 (p <= 7.1e-10).

**Findings.**

1. **The dial channel subtracts.** Adding y roughly halves greedy success (25.7 ->
   11-15%) and drags bidirectional from 45.0 to 23-26%. The xz channels alone ARE the
   control row; every point of difference is the causal contribution of the dial.
2. **Construction is now exonerated; the information content is the cause.** This is
   the fifth distance-as-angle configuration tested (cdial linear/log, cbear, the
   Phase 3c hybrids, now clock3d) and the first that is geometrically well-posed -
   symmetric, rootless, reversal-consistent, solved rather than accumulated. It still
   loses, and for the reason argued in advance: edge weights are already visible to
   the router for free in the adjacency; re-encoding them geometrically adds no
   routable information but displaces nodes off the true map, corrupting the
   direction signal greedy consumes. A handful of queries do get rescued (14-15)
   where the displacement happens to dodge a local minimum, but 3-5x as many break.
3. Channel balancing (c3d-bal vs c3d-raw) softens the damage, consistent with Phase
   3c: the less the dial weighs, the closer to the control - the optimum is weight
   zero.

**Verdict:** distance-as-angle is now closed with a clean causal ablation on top of
the four earlier negatives. The surviving homes for edge weights remain the
symmetric channels: step length / radius (weighted Sarkar - still the open item),
never angle.

## Phase 5c: clock3d on scale-free graphs vs Sarkar - dominated, and the apparent gains are an artifact

**Setup** (`experiments/phase5c_clock3d_scalefree.py` -> `results/phase5c_clock3d_scalefree.csv`).
Scale-free graphs have no geography, so c3d's xz base map is lmds16 (the Phase 4
Euclidean contender) - making plain lmds16 the exact ablation control. The Phase 4
graphs are also unit-weight, so a sixth graph was added where the dial has real
content: **pso2k-w**, the same PSO graph with every edge weighted by the true
hyperbolic distance between its endpoints.

**Headline: Sarkar dominates everywhere.** Best c3d cell anywhere: bi-ang 85.7%
on pso2k-w, exploring ~12. Sarkar on the same graph: bi 100%, exploring ~6.
Head-to-head McNemar on pso2k-w: greedy sarkar wins 142 / loses 3 (p=2e-38),
bi sarkar wins 54 / loses 0 (p=1e-16). On hk8k: bi/sarkar 93.7% vs bi/c3d 55-62%.

**The trap (caught by `experiments/diag_c3d_stretch.py`):** c3d appeared to beat
lmds16 on every graph (e.g. pso2k greedy 13.3 -> 52%). But on unit-weight graphs
every edge has the same dial slope c, and y_v - y_u = c(x_v - x_u) is solved
*exactly* by y = c(x - mean) - a scaled copy of x - which the dial_weight
normalization then amplifies from ~1e-16 to full geographic RMS. Measured:
corr(y, x) = -1.0000 on ba1k. So on all unit-weight graphs "c3d" is literally
lmds16 with a duplicated, rescaled first axis, and every gain there is an
**anisotropic axis-stretch artifact containing zero distance information.**
Even on pso2k-w, corr(y, x) = -0.92: y is still 92% a copy of x.

**Deconfounded control** (lmds-stretch = same (x, a*(x-mean), z) with no weight
info, paired on pso2k-w): c3d vs stretch - greedy-dist 52.0 vs 50.0% (p=0.50,
n.s.); bi-dist 82.0 vs 76.7% (p=0.04, marginal); bi-ang 85.7 vs 83.0% (p=0.30,
n.s.); greedy-ang 56.0 vs 31.3% (p=2e-13) - the one clear win, but its control
collapses under angle scoring because a perfectly duplicated axis degenerates
angle geometry, so even this is not cleanly "dial signal." Net: the dial's real
contribution on the most favorable graph ever constructed for it is between
zero and a few points, pending fresh-query confirmation nobody should bother
running given Sarkar's 100% at half the exploration.

**Side findings worth keeping:**

1. **Bidirectional rescues even mediocre embeddings**: bi/lmds16 hits 89.3% on
   ba1k and 82.3% on ba8k (greedy: 44.0 / 18.3%) - the protocol contributes more
   than this entire embedding family.
2. **LMDS improves sharply when weights carry metric content**: greedy/lmds16
   13.3% on unit pso2k vs 47.3% on pso2k-w - graph distances become honest
   hyperbolic distances and the MDS embedding stops lying.
3. Methodological: the dial_weight normalization amplifying a numerically-zero
   channel is a footgun - any future stacked embedding should check residual
   content (e.g. corr with existing axes) before rescaling a channel to parity.

**Verdict:** clock3d does not compete with Sarkar on scale-free graphs in any
cell, and its apparent edge over its own base map is mostly (unit-weight: entirely)
an axis-rescaling artifact. Combined with Phase 5b, the clock program is fully
closed: distance-as-angle adds nothing on roads (well-posed version, causal
ablation) and nothing on scale-free graphs (best-case weighted version,
deconfounded control).

## Phase 5d: compass routing in hyperbolic space - the angle rule does NOT transfer

**Question:** on Athens true coordinates the compass rule (angularly closest neighbor
wins) beats distance-greedy 25.7 vs 22.3% (bi 45.0 vs 42.3). Does it also win on
hyperbolic embeddings, where all our routing so far used the distance score?

**Machinery.** `hyperbolic_compass_score` (routing/greedy.py): the angle at the current
node between the geodesics toward neighbor and target. The Poincare disk is conformal,
so the hyperbolic angle equals the Euclidean angle between the geodesics' initial
directions; Mobius-translating the current point to the origin turns both geodesics
into straight lines, where the direction toward q is just the translated image of q.
4 tests: reduces exactly to angle_score at the origin; invariant under Mobius
translations (hyperbolic isometries) to 1e-9; collinear extremes; degeneracies.
Expectation was recorded in advance as genuinely uncertain, with the "against" reason
being that Kleinberg's delivery guarantee is a *distance*-monotonicity theorem.

**Results** (`experiments/phase5d_hyperbolic_compass.py` ->
`results/phase5d_hyperbolic_compass.csv`; same graphs/queries as Phase 5):

| graph | greedy hdist | greedy hcomp | bi hdist | bi hcomp | McNemar (greedy) |
|---|---|---|---|---|---|
| ba1k | **99.7%** | 93.0% | 100% | 99.7% | 0/20, p=2e-6 |
| hk1k | **96.0%** | 86.3% | 100% | 99.7% | 6/35, p=5e-6 |
| ba8k | **79.7%** | 76.0% | 99.7% | 97.3% | 23/34, n.s. (bi: 1/8, p=0.04) |
| hk8k | **70.7%** | 59.3% | 93.7% | 83.0% | 34/68, p=1e-3 |
| pso2k sarkar | **98.3%** | 90.7% | 100% | 99.0% | 2/25, p=6e-6 |
| pso2k truth | 100% | 99.7% | 100% | 100% | 0/1, n.s. |

**Findings.**

1. **Compass loses to distance-greedy on every Sarkar embedding** (significant on 4 of
   5 graphs for greedy; on hk8k for bi too), with worse stretch and more exploration
   everywhere. The Athens result inverts in hyperbolic space.
2. **The mechanism is the one recorded in advance:** Sarkar embeddings carry most of
   their information in the radial coordinate (depth in the tree), and the delivery
   guarantee is distance-monotonicity. The compass rule throws the radial signal away.
   Supporting evidence: on the *continuous* ground-truth embedding (pso2k truth, no
   tree structure) compass is statistically indistinguishable from distance (99.7 vs
   100%) - the gap is specific to tree embeddings, not to hyperbolic geometry per se.
3. **The score rule must match the geometry, like the geometry must match the
   topology.** The full pattern: angle rule wins on flat, honest, planar maps (Athens
   +3.4 pts); distance rule wins on hyperbolic tree embeddings (up to +11 pts). Neither
   rule is universally better - a second, smaller 2x2 sitting inside the first.

**Status:** hyperbolic routing stays on the distance score everywhere; compass stays
the Athens/Euclidean recommendation. No tuned parameters (two fixed rules, paired
tests). Open items unchanged: d-D Sarkar, weighted Sarkar, CAIDA.

## Phase 5e: curvature relief on Athens - well-posed, harmless, and null

**Spec (user):** keep the geographic map as the flat plane; lift winding roads out of
it on y so embedded edge lengths equal true road lengths, linearly, 1 m of excess road
= 1 m of displacement: |y_v - y_u| = sqrt(w^2 - chord^2). Unlike the closed clock
program this puts distance on a *length* channel (symmetric under reversal,
geometrically well-posed) and the solved relief aggregates curvature globally -
information a router cannot read from its incident edges. Solved by 1D stress
majorization (fix signs from current y, sparse least squares, iterate to sign
fixpoint; exact on trees). `src/compass/embedding/relief.py`, 4 tests (exact lift,
flat straight roads, determinism). Expectation recorded in advance: uncertain.

**Results** (`experiments/phase5e_relief.py` -> `results/phase5e_relief.csv`; same 300
seed-42 Athens queries; both score rules, both protocols):

| algorithm | true2d | relief | McNemar (wins/losses) |
|---|---|---|---|
| greedy-ang | 25.7% | 26.0% | 2/1, p=1.0 |
| bi-ang | 45.0% | 45.3% | 5/4, p=1.0 |
| greedy-dist | 22.3% | 22.7% | 1/0, p=1.0 |
| bi-dist | 42.3% | 42.7% | 1/0, p=1.0 |

**Findings.**

1. **Null across the board** - 3-9 discordant queries out of 300 per comparison,
   p = 1.0 everywhere. Explored counts and stretch identical to the flat map.
2. **Why it cannot move the needle on Athens:** the relief is tiny relative to the
   map (std 71 m, max 507 m, on a km-scale city) because OSM intersection-to-
   intersection segments are nearly straight - excess ~ 0 for most edges. And the
   failures it could in principle fix (cost misestimation from winding roads) are not
   Athens' failure mode, which is one-way traps and local minima (Phase 4b/5).
3. **The channel argument is confirmed from the other side.** The dial (angle channel)
   actively subtracted 10-22 points (Phase 5b); the relief (length channel) is
   *harmless* - honest distance information on the symmetric channel costs nothing
   even when it adds nothing. Where it could matter: networks whose edge lengths
   genuinely exceed chords (mountain roads, ferries, transit) or amplified relief
   (y scaled up) - but amplification reintroduces the angle-distortion trade-off and
   would be parameter tuning subject to fresh-query confirmation.

**Verdict:** relief is the first weight-encoding embedding that does not hurt - the
length channel is the right home - but on Athens there is nothing for it to encode.
The hyperbolic analog (weighted Sarkar, weights as radial step lengths) remains the
open item where the same idea has real content to work with.

## Phase 5f: the topology plane - cutting geography out of xz collapses everything

**Spec (user):** same lift concept, "fucked up a bit" - the xz plane is no longer the
original map but pure interconnection geometry (force-directed spring layout, weights
deliberately ignored; paths as connective tissue between separated clusters, the node
cloud being what a Delaunay triangulation would triangulate). Distance is cut from the
plane entirely; the full road length lands on y: |y_v - y_u| = w (sign-iteration least
squares, y RMS balanced to plane RMS with the 5c footgun guard). Router recalculates
the 3D vector to target at each node; compass and distance scores, greedy and
bidirectional. Expectation recorded in advance: Phase 3 predicts the manufactured
plane scrambles locality; whether the metric y axis recovers anything was the unknown.

**Results** (`experiments/phase5f_topology_plane.py` ->
`results/phase5f_topology_plane.csv`; same 300 seed-42 Athens queries; spring layout
150s on 8,343 nodes, distance-axis solve 0.8s):

| algorithm | true2d | topo2d (plane only) | topo3d (plane + distance axis) |
|---|---|---|---|
| greedy-ang | 25.7% | 3.7% | 2.3% |
| bi-ang | 45.0% | 5.7% | 5.7% |
| greedy-dist | 22.3% | 4.0% | 0.3% |
| bi-dist | 42.3% | 5.3% | 4.7% |

McNemar: topo3d vs topo2d - n.s. everywhere except greedy-dist, where the distance
axis significantly *hurts* (1 win / 12 losses, p=3.4e-3). topo3d vs true2d -
catastrophic (losses 66-119 of 300, p down to 1.8e-34).

**Findings.**

1. **The spring plane alone collapses to 3.7-5.7%**, joining LMDS (~3%) and KK
   (inverted) in the Phase 3 graveyard: any Euclidean plane manufactured from
   connectivity scrambles the local geographic correspondence greedy consumes. "Pure
   geometry of the interconnections" is precisely the information that does NOT
   suffice on a road network.
2. **The distance axis cannot compensate for a dishonest plane** - null on three
   protocol/score combinations, negative on the fourth. y is a 1D embedding of a 2D
   city metric (inherently high distortion), and a metric modifier on a scrambled
   plane modifies noise. Together with 5e this brackets the length channel: harmless
   on an honest plane, helpless on a dishonest one. The plane carries the routing
   signal; y is at best a small modifier.
3. **Bidirectional amplifies workable maps but cannot fix broken ones**: bi lifted
   lmds16 to 80-90% on scale-free graphs (5c) yet lifts topo2d only to 5.7% here -
   same pattern as athens/sarkar (5%). Protocol rescues require a map that is at
   least locally right.

**Verdict:** negative, with a clean two-way ablation. On road networks the xz plane
must be the geographic map; connectivity layouts belong to the hyperbolic side (where
Sarkar already does this job properly). The 3D lift family is now fully mapped:
honest plane + excess lift = null (5e); topology plane + full lift = collapse (5f);
the only standing winner over raw geography remains the protocol (bidirectional,
Phase 5).

## Phase 5g: weighted Sarkar - the radial channel carries weights safely but buys nothing

**Build.** `weighted_sarkar_coords(adj, scale="linear"|"log")` in embedding/sarkar.py:
the fixed step tau is replaced by per-edge radial lengths proportional to the (scaled)
edge weight, normalized so the heaviest root-to-leaf path spends the 30-unit precision
budget. Shares the BFS-tree/Mobius placement skeleton (refactored into _bfs_tree/_place;
unweighted behavior reproduced exactly - regression-tested to 1e-12). 5 new tests: star
radial distances match scaled weights, chains compose additively (degree-2 nodes
continue straight, so d(0,2) = d(0,1) + d(1,2) on one geodesic), log compresses heavy
tails, and **greedy delivery stays 100% on weighted random trees** - the Kleinberg
guarantee survives varying step lengths. 86 tests total.

**Results** (`experiments/phase5g_weighted_sarkar.py` ->
`results/phase5g_weighted_sarkar.csv`; pso2k-w = PSO graph with true hyperbolic edge
lengths, the best case a weighted embedding could ask for; same seed-42 queries):

| graph | algorithm | success | stretch | paired vs sarkar |
|---|---|---|---|---|
| pso2k-w | greedy/sarkar | 98.3% | 1.20 | - |
| pso2k-w | greedy/wsark-lin | 94.7% | 1.18 | success +0/-11, p=1e-3 |
| pso2k-w | bi/sarkar | 100% | 1.12 | - |
| pso2k-w | bi/wsark-lin | 99.7% | 1.14 | stretch better/worse 14/32, p=0.011 |
| pso2k-w | bi/wsark-log | 100% | 1.13 | stretch better/worse 4/14, p=0.031 |
| pso2k-w | bi/truth | 100% | 1.02 | (the ceiling) |
| athens | all variants | 2.7-5.0% | - | all n.s. - one-way edges untouched |

**Findings.**

1. **Metric honesty trades against separation, and separation is what routing needs.**
   Weighting means light edges get *short* radial steps, and short steps crowd
   siblings - the same crowding that causes the 8k ceiling. Linear weighting costs
   11 greedy successes (p=1e-3) and makes stretch *worse* on paired sign tests
   despite similar means. The unweighted construction's uniform budget-maximal steps
   are already the right allocation.
2. **The stretch gap to truth (1.12 vs 1.02) is tree detours, not step dishonesty.**
   Making tree-path distances honest cannot help routes that detour through the tree
   in the first place; truth coordinates win because they use the full graph geometry,
   not because their distances are better calibrated.
3. **The weights-into-geometry program is now complete, and the answer is: don't.**
   Angle channel: actively subtracts (5b/5c). Euclidean length channel: harmless but
   null on an honest plane (5e), helpless on a dishonest one (5f). Hyperbolic radial
   channel: safe for delivery but costs separation and buys no stretch (5g). In every
   case the router already reads edge weights for free from the adjacency; geometry's
   one job is locality/topology, and every attempt to make it also carry the metric
   has been neutral at best.

**Verdict:** negative-leaning null; unweighted Sarkar remains the scale-free champion.
Remaining open items: d-dimensional Sarkar (the one embedding idea still standing,
targets crowding directly), CAIDA AS snapshot, notebook updates for 5d-5g.

## Phase 5h: 3D Sarkar - the crowding ceiling is gone; 100% pure greedy on every scale-free graph

**Build.** `sarkar_nd_coords(adj, dim, seed)` in embedding/sarkar.py: the same BFS-tree
construction in the d-dimensional Poincare ball. Children fan out on a (d-1)-sphere
instead of a circle (seeded repulsion code, cached per fan-out size, rotated so one
slot faces the parent); Mobius translation generalizes via gyrovector addition. The
radial precision budget (depth x tau <= ~30) is dimension-independent - what dimension
buys is *separation at the same tau*, which Phase 4 measured as the cause of the 8k
ceiling. Numerical note that mattered: the textbook gyrovector denominator
1 + 2<a,b> + |a|^2|b|^2 cancels catastrophically when translating a nearby near-rim
point to the origin (it is the *square* of the 2D complex denominator's conditioning);
the exact refactoring |a+b|^2 + (1-|a|^2)(1-|b|^2) has only non-negative terms and
fixes it. Points are also projected back to norm <= 1-1e-12 after each step. 5 tests:
gyrovector form matches the 2D complex form to 1e-12, Mobius translation is an
isometry in 3D, rotation/sphere-code properties, the tree-delivery theorem gate in 3D
and 4D, BA-500 sanity. 91 tests total.

**Results** (`experiments/phase5h_sarkar_nd.py` -> `results/phase5h_sarkar_nd.csv`;
same seed-42 queries; sarkar = 2D control):

| graph | greedy 2D | greedy 3D | bi 2D | bi 3D | stretch 2D->3D (greedy) | McNemar greedy |
|---|---|---|---|---|---|---|
| ba1k | 99.7% | **100%** | 100% | 100% | 1.48 -> 1.23 | 1/0 |
| hk1k | 96.0% | **100%** | 100% | 100% | 1.20 -> 1.08 | 12/0, p=5e-4 |
| ba8k | 79.7% | **100%** | 99.7% | 100% | 3.17 -> 1.24 | 61/0, p=9e-19 |
| hk8k | 70.7% | **100%** | 93.7% | 100% | 2.23 -> 1.27 | 88/0, p=6e-27 |
| pso2k | 98.3% | **100%** | 100% | 100% | 1.14 -> 1.04 | 5/0 |
| athens | 3.0% | 3.0% | 5.0% | 6.3% | - | all n.s. |

**Pure memoryless greedy: 100% delivery on every scale-free benchmark, exploring ~7
nodes against Dijkstra's ~4,000, at stretch 1.04-1.27. Zero queries lost anywhere.**
Confirmed on 2,000 fresh seed-43 queries per 8k graph: 4,000/4,000 delivered. 5D adds
nothing over 3D (identical success, near-identical stretch): separation saturates at
the first extra dimension. No parameters were tuned (dim 3 and 5 both reported; tau
and root from the precision argument as always).

**Why the mechanism checks out:** scale-free crowding is hub fan-out. A BFS tree
rooted in the hub core is shallow (tau stays large), but hubs place hundreds of
children - on a circle at 8k that is ~1 degree apart, below double-precision
resolution at depth; on a sphere the same fan-out sits ~10+ degrees apart. The fix
lands exactly where the diagnosis pointed.

**Athens is the differential diagnostic, and it confirms the 4b causal split:** 3D
removes crowding (cause 1) yet Athens stays at 3-6% - so the binding constraint there
was always the 58% one-way edges (cause 2), which break the tree-delivery theorem and
which no geometry can fix. The 2x2 law stands untouched.

**Verdict: this is the project's headline result.** On scale-free topology, pure
greedy on 3D Sarkar coordinates - one O(V+E) BFS pass plus spherical fan-out, no
global state, no memory, no backtracking, not even bidirectionality needed - delivers
100% at stretch ~1.25 while touching ~0.2% of the nodes Dijkstra settles. It clears
the BPK 2010 literature bar (~97%, stretch ~1.1, with ML-fitted coordinates) using
purely combinatorial construction. Remaining open: CAIDA AS snapshot (real-world
validation), notebooks for 5d-5h.

## Related-work positioning: Sala et al. 2018 and HS-DTE (ICML 2025)

**Confirmations.** Our measured float64 budget (depth x tau <= ~30) and the 2D 8k
ceiling are Sala et al.'s precision-fidelity tradeoff observed as *routing* failure;
their log(max-degree) angular-resolution term is our hub-crowding diagnosis, and their
d-dimensional spherical-code generalization predicts exactly what Phase 5h measured
(separation, not radial budget, is what dimension buys). HS-DTE (van Spengler &
Mettes, ICML 2025, "Low-distortion and GPU-compatible Tree Embeddings", arXiv
2502.17130) names the same two limitations we hit independently: poorly separated
hypersphere placements (their "highly separated" optimization ~ our repulsion code)
and precision arithmetic vs real hardware (their floating-point expansions; our
factored gyrovector form |a+b|^2 + (1-|a|^2)(1-|b|^2) solved the conditioning half in
plain float64).

**Key difference - the objective.** Sala/HS-DTE optimize embedding *distortion*; we
optimize *delivery*. Phase 5g is where these anti-correlate: weighted steps improve
metric honesty but cost routing success (separation loss). Neither paper reports
greedy success rates; the routing-side relatives are BPK 2010 (~97%/1.1 bar, which
3D Sarkar clears at 100%/~1.25) and Blasius/Friedrich et al., JEA 2020.

**Pros of ours:** end-to-end plain float64 (construction AND every query-time distance
comparison - a systems advantage for decentralized routing), O(V+E) with no training,
routing-complete evaluation with paired tests + fresh-query confirmation, and an
honest failure map (directed roads). **Cons:** the ~30 budget will re-hit at greater
depth (HS-DTE's expansion arithmetic is the scaling answer; natural hybrid = their
arithmetic under our evaluation); "5D adds nothing" is benchmark-specific (fan-out
bound); repulsion has no provable separation bound (vs spherical codes); we do not
measure distortion; static construction; CAIDA validation still open.

## Close read: Blasius, Friedrich, Katzmann, Krohmer - "Hyperbolic Embeddings for Near-Optimal Greedy Routing" (ALENEX 2018 / JEA 2020)

**Their method.** The "adaptive embedding": a Kleinberg/Sarkar-family spanning-tree
construction in the 2D hyperbolic plane where each node sits at the center of an ideal
deg(v)-gon (polygon size adapts to local degree instead of Kleinberg's global max
degree), with a gap rule so every edge's perpendicular bisector separates the two
subtrees. Theorem 3.1 gives a complete characterization: a tree embedding is greedy-
routable iff every edge's perpendicular bisector separates the tree - a cleaner theory
frame than monotonicity-counting for our open item on why shortcuts preserve delivery.
Delivery on the tree (hence the graph) is guaranteed by construction.

**Their results.** Internet graph (13,204 nodes): 100% success, stretch 1.063;
as-caida (26,475): 100%, 1.074 (MPFR) / 100%, 1.098 after rounding coordinates to
doubles. Across ~30 real + generated networks, most reach 100% even with double-
rounded coordinates. Their degrees-of-freedom study: spanning tree choice dominates
stretch (random 37.5% -> BFS 18.2% -> max-betweenness-centrality tree 14.0% average);
child order is irrelevant for stretch; root choice (minimize max radius, our double-
sweep equivalent) matters for precision. Their Fig. 6 is our precision budget measured
from the other side: with double coordinates, success collapses once max radius
exceeds ~50 (native polar representation; one embedding at radius 362 failed even at
300 decimal digits). Robustness: their tree embeddings degrade faster than BPK's
under failures (5% node deletion -> 91.4% on the Internet graph) because every
deleted node cuts the spanning tree.

**What this changes for us.**

1. **Novelty claim revised (recorded in notebook 06):** 100% greedy delivery on real
   scale-free networks with double-representable coordinates is theirs, not ours -
   guaranteed by construction, demonstrated at 26k nodes in 2018. What remains ours:
   float64 end-to-end *including construction* (they require 300-digit MPFR to build
   and call this "rather unsatisfying"; HS-DTE's expansions are the other answer);
   dimension as the precision lever (their whole study is 2D - tree choice and root
   choice attack the same wall we cleared by adding an angular dimension); the
   distortion-vs-delivery anti-correlation (5g) and bidirectional front-meeting (5)
   are untouched by their work.
2. **Our stretch has known headroom: we use plain BFS trees.** Their best lever was
   the betweenness-centrality maximum spanning tree (14.0% vs BFS 18.2% average
   stretch). Plugging a BC-tree into sarkar_nd_coords is a drop-in experiment and the
   new top item on the fix list. Their "child order irrelevant for stretch" finding
   also predicts our spherical separation matters for success, not stretch -
   consistent with what we observed (5h success up, stretch still ~1.25).
3. **CAIDA now has a direct reference point:** as-caida, 26,475 nodes, 100%/1.07 (2D,
   MPFR construction). Our planned run should report the same graph with float64
   construction and 3D coordinates.
4. **Robustness protocol worth adopting:** 5/10/15% node and edge deletions; tree
   embeddings' fragility (every failure cuts the tree) applies verbatim to ours -
   likely our weakest unmeasured axis, and where bidirectional may genuinely help
   (alternate trees on the reverse walk would be the interesting variant).

## Phase 6a: diagnostics batch - replication, strata, tree usage, precision

**Run first because the fix list said so** (`experiments/phase6a_diagnostics.py` ->
`results/phase6a_diagnostics.csv`; ba8k + hk8k x graph seeds 42-46, 300 uniform
queries each + 4x200 stratified on seed 42, 3D Sarkar).

**The separation guard caught a real bug before any result ran.** At fan-out k=544
(hk8k seed-46 hub) the repulsion sphere code reached min angle 0.0076 < the 0.0104
equatorial-circle floor - the inverse-cube force with a global step destabilizes at
large k. Fixed by switching dim-3 codes at k>=16 to the deterministic golden-spiral
(Fibonacci) lattice: near-optimal ~3/sqrt(k) separation, O(k) instead of O(k^2 x
iters), no randomness. Tests now assert the floor up to k=2000. This supersedes the
repulsion codes used in Phase 5h - and replication below validates the change.

**Findings.**

1. **The headline replicates: 100.0% greedy on all 10 graph instances** (min = max =
   1.000 across seeds, both families), and the golden-spiral codes slightly *improve*
   stretch vs 5h (ba8k 1.20 vs 1.24; hk8k 1.19 vs 1.27). Bi: 100%, stretch 1.12.
2. **No hidden stratum weakness**: hub-hub, hub-leaf, leaf-hub, leaf-leaf all 100%.
   Stretch is worst for hub-hub (1.30-1.31; short optima inflate the ratio) and best
   for leaf-leaf (1.18-1.21).
3. **Greedy walks the tree ~85-86% of its steps** (p10 0.667, p90 1.0). Stretch IS
   tree detours -> the BC-tree experiment (Tier 2) is well-motivated.
4. **Monotonicity margin**: median per-step distance decrease ~2.4-2.7 hyperbolic
   units - a huge safety cushion - but the 1st percentile of per-query minima is
   *negative*: ~1% of delivered queries contain at least one distance-increasing
   step. Our visited-set greedy survives these where Kleinberg-strict greedy would
   fail; the 100% is partly the protocol's, not purely the embedding's.
5. **32-bit coordinates suffice - if you build big and round.** Rounding the
   float64-budget embedding to float32 (rim clamped to 1-1e-6, radius ~7.6): ba8k
   100% on all seeds, hk8k 99.7% (min 99.3), stretch unchanged. The radial ordering
   at the rim is destroyed by clamping and routing barely notices - angular
   separation carries it. But *rebuilding* with a float32-sized budget (tau x depth
   ~ 14) collapses to 43-64% at stretch 4-5.7: shrinking tau costs separation, the
   same mechanism as 5g and the 8k ceiling. Build-precise-then-round (the Blasius
   et al. protocol) is right; budget-to-the-storage-precision is wrong.

**Status:** headline de-risked on all four axes. Tier 2 next: BC-tree (stretch lever,
now gatekeeper-approved), then the size/depth sweep.

## Phase 6b: BC-trees - the JEA stretch lever is real, and it is precision-coupled

**Setup** (`experiments/phase6b_bctree.py` -> `results/phase6b_bctree.csv`). Three
spanning trees under the same 3D construction: BFS (control), the JEA
betweenness-centrality maximum spanning tree (`bc_spanning_tree`, 256-pivot
approximate betweenness), and a depth-preserving hybrid (`bc_bfs_tree`: every node
keeps its exact BFS depth, but picks the highest-betweenness edge among its
depth-minimal parents - the lever at zero depth cost). Watch-item recorded in
advance: BC-trees can come out deeper, shrinking tau.

**Results (greedy success / stretch; bi in parens):**

| graph | bfs | bc | bcbfs | depth bfs/bc/bcbfs |
|---|---|---|---|---|
| ba1k | 100% / 1.23 (1.14) | 100% / **1.09** (1.06) | 100% / 1.23 (1.11) | 6 / 5 / 6 |
| hk1k | 100% / 1.08 | 100% / 1.09 | 100% / 1.07 | 5 / 6 / 5 |
| ba8k | 100% / 1.22 (1.12) | **84.7% / 4.50** (99.3/2.53) | 100% / 1.23 (1.13) | 6 / **9** / 6 |
| hk8k | 100% / 1.27 (1.15) | **79.0% / 2.26** (96.7/1.80) | 100% / 1.27 (1.14) | 6 / **8** / 6 |
| pso2k | 100% / 1.05 (1.04) | 100% / 1.03 (1.02) | 100% / **1.03** (1.02) | 5 / 6 / 5 |

Paired sign tests: bc on ba1k is a decisive stretch win (107/27, p=2e-12) - the JEA
lever verified; bc on ba8k/hk8k is a decisive loss on BOTH success (0/-46, 0/-63) and
stretch (22/202, 57/123) - the watch-item fired: 2-3 extra depth levels shrink tau
from 5.0 to ~3.3 and the crowding ceiling returns even in 3D. The hybrid never loses
(success 100% everywhere, no significant stretch regressions) but captures only a
small slice of the win: significant on pso2k (37/16, p=5e-3; 1.05->1.03) and ba1k bi
(40/19, p=9e-3), null at 8k - with parents constrained to BFS depth, the tie-break
freedom is too small to matter on BA-family graphs.

**Findings.**

1. **The JEA stretch lever is real (ba1k: 1.23 -> 1.09) but inherently spends tree
   depth, and depth is the float64 budget.** Their MPFR construction never pays for
   depth; ours does. Under a fixed precision budget, tree choice trades stretch
   against separation - and separation is binding at 8k.
2. **This is the third instance of the project's central tradeoff**: weighted radial
   steps (5g), float32-sized budgets (6a), and now BC-trees all spend the precision
   budget on something other than sibling separation, and all lose. Geometry quality
   under fixed precision IS separation.
3. **Production guidance**: BFS tree at scale (safe, 100%); bcbfs where the graph is
   small/shallow and stretch matters (free, occasionally wins); full BC-tree only
   with extended-precision construction (the HS-DTE hybrid again).

**Status:** fix-list item 0 closed with a qualified answer. Remaining Tier 2: the
size/depth sweep. Then CAIDA.

## Phase 6c: the size/depth sweep - two walls, and dimension is a ladder

**Setup** (`experiments/phase6c_size_depth.py` -> `results/phase6c_size_depth.csv`).
Two axes deliberately separated: the scale axis (BA/HK at 32k and 100k - depth stays
7, hub fan-out grows to 668) and the depth axis (uniform random trees n=1k-64k -
fan-out stays ~7, depth grows ~sqrt(n) from 50 to 453, tau = 30/depth -> 0.07; trees
make every failure purely the precision wall, since delivery at infinite precision is
the theorem). Prediction recorded in advance: the depth wall is dimension-independent,
the fan-out wall is not. Both confirmed.

**Scale axis (success greedy / bi):**

| graph | n | fan-out | 2D | 3D | 5D |
|---|---|---|---|---|---|
| ba32k | 32k | 476 | 49.0 / 96.3% | 98.7 / 100% | - |
| hk32k | 32k | 591 | 29.0 / 71.7% | 90.0 / 98.7% | **100% / 100%** (1.22/1.15) |
| ba100k | 100k | 668 | 43.3 / 97.0% | 95.3 / **100%** | - |

bi/s3d at 100k: 100% exploring 16 nodes vs dijkstra's 49,879 (~3,000x). The hk32k 5D
check (one-off, same 300 queries) **falsifies "5D adds nothing"** right where Phase
5h's caveat said it might: at fan-out ~591 even 3D crowds, and the extra dimensions
restore 100% at stretch 1.22. Dimension is a scaling ladder - 2D holds to ~1k, 3D to
~32k-100k (BA), 5D beyond - because sphere-code separation at fixed tau grows with
dimension while fan-out grows with n.

**Depth axis (trees; stretch is 1.00 whenever delivered):**

| graph | depth | tau | 2D greedy | 3D greedy | 3D bi |
|---|---|---|---|---|---|
| tree1k | 50 | 0.60 | 33.7% | 50.7% | 62.0% |
| tree4k | 115 | 0.26 | 8.3% | 9.3% | 9.3% |
| tree16k | 178 | 0.17 | 1.3% | 1.7% | 1.7% |
| tree64k | 453 | 0.07 | 0.0% | 0.0% | 0.3% |

The depth wall sits at ~depth 50 in float64 and is dimension-independent (2D ~ 3D
from depth 115 on), as predicted: depth spends the radial budget, dimension only buys
angular room. Athens (depth 76) is well past the wall - Phase 4b's 3% now has a
quantitative location, not just a cause. Bidirectional helps only near the wall
(50.7 -> 62.0% at depth 50: meeting in the middle halves the depth each walker must
resolve) and is powerless deeper.

**The complete failure map of the construction in float64:**

- fan-out wall: climbs with dimension (2D ~8k -> 3D ~32k-100k -> 5D beyond); cheap
  to push (one more coordinate per node).
- depth wall: ~50 BFS levels regardless of dimension; only extended-precision
  construction (JEA MPFR, HS-DTE expansions) or protocol tricks (bi buys ~2x) push it.
- scale-free graphs live safely below both walls (depth ~ log n); roads and random
  trees (~sqrt(n) diameter) cross the depth wall by a few thousand nodes.

**Status:** fix-list item "find the new ceiling" closed - there are two, now mapped.
CAIDA next (depth ~7 expected: well inside both walls).

## Phase 6d: CAIDA - the real Internet, head-to-head with the literature

**Setup** (`experiments/phase6d_caida.py` -> `results/phase6d_caida.csv`).
as-caida20071105 from SNAP (fetch: `curl -L -o $TEMP/as-caida.tar.gz
https://snap.stanford.edu/data/as-caida.tar.gz` then extract the 20071105 txt into
`data/`): 26,475 ASes, 53,381 undirected links, hop metric, largest CC - the exact
snapshot in Blasius et al.'s Table 1 (their adaptive 2D embedding: guaranteed 100% /
stretch 1.074 with 300-digit MPFR construction; 100% / 1.098 rounded to doubles).
Measured geometry: depth 9 (inside the depth wall), max fan-out 2,181 (the real
Internet is far hub-ier than BA - past 3D's ~600 crowding onset, so the Phase 6c
ladder predicts 5D is needed). `_sphere_points` gained a cheap path for dim>=4,
k>=256: random codes already clear the separation floor by an order of magnitude in
roomy high-dimensional spheres, so no O(k^2) repulsion at fan-out 2,181.

**Results (300 seed-42 queries):**

| algorithm | success | explored | stretch |
|---|---|---|---|
| dijkstra | 100% | 12,735 | 1.00 |
| greedy/s2d | 19.7% | 8 | 2.10 |
| greedy/s3d | 53.7% | 7 | 1.56 |
| **greedy/s5d** | **98.3%** | **5** | **1.14** |
| bi/s3d | 81.0% | 10 | 1.47 |
| **bi/s5d** | **100%** | **6** | **1.07** |
| greedy/s3d-bcbfs | 44.7% | 8 | 1.74 |

Fresh-query confirmation (2,000 seed-43): greedy/s5d 99.30%, **bi/s5d 2,000/2,000 =
100.00%**.

**Findings.**

1. **The dimension ladder holds on the real Internet**: 2D 19.7% -> 3D 53.7% -> 5D
   98.3% greedy, exactly tracking fan-out 2,181 vs the measured crowding onsets.
2. **bi/s5d matches the literature's guaranteed-delivery result - 100% / 1.07 vs
   their 100% / 1.074 - with float64 end-to-end.** Cost comparison: their nodes carry
   2 coordinates at 300 decimal digits (~2,000 bits) plus a delivery guarantee; ours
   carry 5 doubles (320 bits), no guarantee, same measured outcome, exploring 6 nodes
   vs dijkstra's 12,735. greedy/s5d alone (98.3%/1.14) also clears the BPK 2010 bar
   (~97%/1.1) with purely constructed coordinates.
3. **bcbfs hurt on CAIDA** (44.7% vs plain s3d 53.7%): betweenness tie-breaking
   concentrates children onto the giant hubs, growing the worst fan-out - the coupled
   budget again, this time spent on fan-out concentration instead of depth. The
   spanning-tree levers keep showing the same face: under fixed precision, whatever
   the tree optimizes, separation pays for it.

**Status:** real-world validation complete. Remaining from the fix list: directed
delivery (Athens, reciprocal-subgraph tree), robustness protocol (5/10/15%
deletions), notebook 07 for Phases 6a-6d.

### Phase 6d correction (user catch): the right comparator is their double-rounded row

Finding 2 above overstated our position. Blasius et al.'s Table 1 has TWO as-caida
results: the MPFR-precision one (stretch 1.074, BC OCA) and a **double-rounded one:
100% success / stretch 1.098 with the BFS/Ran technique - i.e., they already have a
working float64-storage result on CAIDA at 2 doubles = 128 bits/node, plain
memoryless greedy.** The honest comparison:

| | Blasius double-rounded | ours (5D) |
|---|---|---|
| storage/node | **128 bits** | 320 bits |
| memoryless greedy | **100%** / 1.098 | 98.3% / 1.14 |
| with protocol state (bi) | - | 100% / **1.07** |
| construction arithmetic | 300-digit MPFR, rounded | **float64 end-to-end** |
| delivery guarantee | at construction precision | none |

What survives as ours: the construction never leaves float64 (their pipeline requires
a multiple-precision library, which they themselves call unsatisfying - but it is an
offline, one-time cost an operator can pay); bi/s5d's stretch edge (1.07 vs 1.098);
and the dimension-ladder account of *why* dimensions substitute for construction
precision. What does not survive: any claim that we match them at lower cost - on
storage and on memoryless routing, their double-rounded result is better. Comparable,
not superior.

## Phase 6e: adaptive edge lengths (user call) - 3D + adaptive = 100% memoryless greedy on the real Internet

**Proposal (user):** adopt Blasius et al.'s adaptive polygon sizing in our 3D/5D
construction. **Generalization:** their ideal-polygon radius ell(m) answers "how far
out must directions 2*pi/m apart sit to stay bisector-separated"; any two directions
span a totally geodesic 2D plane, so the formula applies in d dimensions with the
*measured* sphere-code angle: m_eff = 2*pi/theta_k, edge length =
2*max(ell(parent), ell(child)). Hubs get long edges, leaves short ones; reduces
exactly to their construction in 2D. `sarkar_nd_coords(..., adaptive=True)`,
ell cached per fan-out; 98 tests incl. the Lemma 3.2 formula and tree-delivery gates.

**Results** (`experiments/phase6e_adaptive.py` -> `results/phase6e_adaptive.csv`):

| graph | embedding | greedy | bi | stretch (greedy) | McNemar ada vs fix |
|---|---|---|---|---|---|
| caida | s3d-fix | 53.7% | 81.0% | 1.56 | - |
| caida | **s3d-ada** | **100%** | **100%** | **1.09** | 139/0, p=3e-42 |
| caida | s5d-fix | 98.3% | 100% | 1.14 | - |
| caida | s5d-ada | 99.7% | 99.7% | 1.11 | n.s. |
| hk32k | s3d-ada | **100%** | 100% | 1.26 | 30/0, p=2e-9 |
| tree4k | all | ~10% | ~10-13% | 1.00 | n.s. |

Fresh-query confirmation (2,000 seed-43, caida s3d-ada): greedy 2,000/2,000 =
100.00%, bi 2,000/2,000 = 100.00%.

**Findings.**

1. **The headline: 3D + adaptive lengths delivers 100% pure memoryless greedy on the
   real Internet at stretch 1.09** - statistically equal to Blasius et al.'s
   double-rounded result (100%/1.098) - with float64-end-to-end construction, 192
   bits/node (3 doubles; theirs 128 + MPFR construction + guarantee). Adaptive fixes
   exactly what fixed tau gets wrong: tau=3.33 everywhere starves the fan-out-2,181
   hub, which needs ~8.2; adaptive supplies each edge what its endpoints demand.
   Dimension and adaptivity compose: 5D needed no help (s5d-ada ~ s5d-fix), 3D did.
2. **Predictions scorecard (recorded in advance):** CAIDA-3D dramatic improvement -
   right. Max radius shrinks - WRONG on CAIDA (28.3, at the float64 clamp: chains
   through several big hubs accumulate ~8/hop, exceeding fixed tau's 26.7; right on
   hk32k, 22.6 < 26.3). tree4k gets worse - wrong: unchanged ~10% (n.s.), adaptive
   neither fixes nor breaks the depth wall.
3. **The radius miss has a cost: float32 storage breaks on adaptive CAIDA** (s3d-ada
   f32: 64.3% greedy vs 6a's 100% on ba8k) - rim points get crushed to r=14.5.
   Adaptive spends radius on hub chains; fixed tau spreads it evenly. Storage-
   precision-sensitive deployments should keep fixed tau or cap hub-chain radii.
4. tree4k confirms once more: nothing but construction precision moves the depth wall.

**Verdict:** adopted. `adaptive=True` + dim=3 is the new recommended configuration
for hub-dominated graphs at float64; the JEA close-read arc (their lever, our
geometry) ends with the two approaches genuinely composed rather than compared.

## Phase 6f: directed Athens - the reciprocal-tree idea dies at step zero, and the real cause stands revealed

**Question:** greedy's delivery fallback is "walk the tree toward the target", which
on a directed graph exists only along tree edges traversable in the needed direction.
Build the spanning tree preferring reciprocal (two-way) edges - one-ways demoted to
optional shortcuts - and does directed Athens finally move? `reciprocal_bfs_tree`
(graph.py) keeps exact BFS depths from the double-sweep root (identical radial
budget) and merely re-picks parents, the bc_bfs_tree pattern; `prefer_reciprocal=False`
is the direction-blind control. Step zero: the reciprocity census. Plus the control
this diagnosis always needed: the same embedding routed on the *undirected* view of
Athens (identical coords and queries, every edge traversable both ways), which
separates directedness cost from everything else.

**Census** (`experiments/phase6f_directed_athens.py` ->
`results/phase6f_directed_athens.csv`): 8,343 nodes, 16,938 directed edges, 7,108
reciprocal (42.0%), 9,830 one-way. **The reciprocal subgraph cannot carry a tree:**
only 4,127 nodes touch any two-way edge at all (4,216 do not), shattered into 732
components, largest 260. Consequently rbfs saves only 226 of the blind tree's 5,894
one-way tree edges (5,668 remain) - the lever has no room to move. Predicted
fragmentation, but not this severe.

**Results** (300 seed-42 queries; embeddings dim=3):

| algorithm | success | explored | stretch |
|---|---|---|---|
| dijkstra | 100% | 4,119 | 1.00 |
| greedy/true (angle) | 25.7% | 43 | 1.23 |
| **bi/true (angle)** | **45.0%** | 73 | 1.19 |
| greedy/s3d-bfs | 2.0% | 25 | 1.24 |
| bi/s3d-bfs | 5.0% | 49 | 1.55 |
| greedy/s3d-rbfs | 2.3% | 24 | 2.09 |
| bi/s3d-rbfs | 5.3% | 47 | 1.61 |
| bi/s3d-rbfs-ada | 6.7% | 46 | 1.54 |
| u-greedy/s3d-rbfs (undirected) | 7.0% | 35 | 1.92 |
| u-bi/s3d-rbfs (undirected) | 12.3% | 66 | 1.58 |

McNemar paired: rbfs vs bfs **null** (greedy 2/1, bi 8/7, p=1.0 both); adaptive
null (as predicted: deep, low-fan-out graph); undirected vs directed on identical
coords/queries: greedy 17/3 (p=2.6e-3), bi 22/1 (p=5.7e-6); bi/true vs bi/s3d-rbfs:
122/3, p=1.5e-32.

**Findings.**

1. **Step zero kills the idea cleanly:** Athens' two-way streets are confetti, not a
   skeleton. A reciprocal-preferring tree is the right construction for a directed
   graph whose reciprocal subgraph is connected; Athens is not that graph, so the
   null is a property of the city, not of the construction. (The machinery and its
   tests stay - graphs with connected reciprocal cores are where to use it.)
2. **The controlled decomposition refines Phase 4b's causal split.** 4b/5h inferred
   "one-way edges binding, not crowding" because 3D fixed crowding everywhere but
   Athens. The undirected control shows that inference was incomplete: with
   directionality *entirely removed*, the same embedding still only reaches 7.0%
   greedy / 12.3% bi - the depth wall (Athens BFS depth 76, past the ~50-level wall
   of Phase 6c, dimension-independent) is the binding cause, with directedness a
   further ~2-3x cost on top (and crowding irrelevant, as 5h showed). Athens' failure
   anatomy, final: depth wall caps tree embeddings at ~12%, one-ways halve that, and
   no tree choice within float64 changes either term.
3. **bi could not pull Athens under the wall** (prediction half-wrong): halving
   effective *path length* does not restore *construction* precision - by depth 76
   the coordinates are already crushed, consistent with 6c's "bi helps only near the
   wall", not past it.
4. **bi/true at 45.0% remains the Athens champion** (122/3 over the best tree
   embedding, p=1e-32): deep, weighted, near-planar road networks want their own flat
   geometry and an angle score, not a hyperbolic tree - the strongest statement yet
   of the Phase 4b lesson that geometry must match topology.

**Verdict:** directed-delivery program closed with a clean negative. For road
networks the recorded recommendation stands: true/projected coordinates + angle
score + bidirectional. Hyperbolic tree embeddings are for graphs that look like
trees from afar (scale-free, hub-dominated, log-depth) - exactly where Phases 5h-6e
took them to 100%.

## Literature sweep: d-dimensional hyperbolic greedy routing (2026-06-12)

Targeted sweep before any writeup claim, prompted by the deflation question ("dimension
is a flat trick everybody knows"). Four threads checked; verdict at the end.

**1. Construction side - the dimension-precision tradeoff is PROVEN, for distortion
(Sala et al., ICML 2018, re-read of the actual text this time).** Their Section 3.3
generalizes Sarkar to the ball H^r with spherical codes, and Proposition 3.1 states
the bound: O((1/eps)(ell/r) log degmax) bits per component for r <= log(degmax)+1,
flooring at O(ell/eps) beyond. In their own words: "increasing the dimension helps
with bushy trees (large degmax), but has limited effect on tall trees with small
degmax" - our two walls, as 2018 theory: dimension divides the fan-out term and
never the path-length term (their lower bound Omega((ell/eps) log degmax) is the
depth wall's irreducibility). They never route - greedy routing appears only in
their related-work survey. Their tau is global (from degmax), not per-node.
HS-DTE/HypFPE (ICML 2025) extends the same representation thread (hyperspherical
separation, FPE arithmetic); still no routing.

**2. Routing side with dimension as a variable - exists, with a DIFFERENT dimension
story (D-Mercator: Jankowski, Allard, Boguna, Serrano, Nat Commun 2023).** Multi-
dimensional model-based embedding (S^D model-corrected Laplacian eigenmaps + MLE
into (D+1)-hyperbolic), navigability evaluated by greedy-routing success and
stretch, D in 1-4. Their finding: success peaks at the network's *native* dimension
(S2-generated networks route best at D=2) - dimension *matching*, not dimension
*monotone*. No tree constructions (Sarkar/Kleinberg uncited), no precision
discussion anywhere. Reconciliation with our monotone ladder (2D 19.7 -> 3D 53.7 ->
5D 98.3 on CAIDA): theirs is a model-fit phenomenon (likelihood geometry), ours a
float64-separation phenomenon (tree geometry); different mechanisms, both real.

**3. Guarantees + precision - solved in 2D by other means.** Kleinberg 2007 (every
graph greedily embeds in H^2 - which is *why* the routing field never needed higher
dims); Eppstein & Goodrich 2008/2011: O(log n) bits/node greedy routing in H^2 via
heavy-path decomposition and a custom dyadic representation - the precision problem
solved by *representation*, where Blasius uses *extended arithmetic* and we use
*dimension*; three distinct strategies for the same wall. Theory bound (Maymounkov
prelim): any metric space greedily embedding all n-node graphs needs dimension
Omega(log n) - dimension as worst-case requirement for guarantees, orthogonal to
our success-rate-under-float64 question.

**4. Contemporary theory (Chiu, Kaufmann, Lakis, Schaller, ETH, arXiv 2606.02856,
June 2026):** geometric routing in GIRGs (the d-dim generalization of hyperbolic
random graphs) - native coordinates, dimension a fixed constant, asymptotic
success/path-length results, no precision angle. Adjacent, not overlapping.

**Verdict.** Nobody found combines (a) Sarkar-style tree construction in H^d,
(b) greedy routing *success* as the metric, (c) fixed machine precision as the
constraint. Sala has (a)+(c) for distortion including the two-wall asymmetry as
theory; Blasius has (b)+(c) in 2D via MPFR; D-Mercator has (b)+dimension with a
different mechanism and no (c). Surviving novelty, post-sweep: (i) the *empirical
transfer* of Sala's Prop 3.1 from distortion to delivery - non-trivial precisely
because Phase 5g showed distortion and delivery anti-correlate, so the transfer
could not be assumed; (ii) the measured wall locations under float64 (fan-out
2D~1k / 3D~32k-100k / 5D beyond; depth ~50 BFS levels) incl. the CAIDA ladder;
(iii) adaptive per-degree edge lengths in H^d (Blasius's 2D lever composed with
the d-dim construction via measured sphere-code angles) - unpublished as far as
found; (iv) stable gyrovector construction, bidirectional protocol results, and
the negative-results map. Obligation: any writeup must cite Sala Prop 3.1 as the
theoretical anticipation of the dimension lever and frame our contribution as its
routing-side confirmation and quantification. Extracted text:
results/sala2018_fulltext.txt (gitignored).

## Phase 6g: Blasius's 2D adaptive embedding built in a float64 Poincare disk - 82%

Script: experiments/phase6g_blasius_float64.py; results/phase6g_blasius_float64.csv.
Their exact construction (equal-angle ideal polygons, tau = 2*max(ell(parent),
ell(child)), BFS tree from the double-sweep centre), built with float64 complex Mobius
arithmetic in the Poincare disk with the project's rim clamp (|z| <= 1 - 1e-12).
as-caida, same 300 queries as 6d/6e: greedy 82.0% / stretch 1.17, bi 91.3% / 1.11
(fixed-tau 2D: 19.7 / 40.0%). Read at the time as "their method needs MPFR; dimension
is what lets us drop it." **Superseded by 6h: the failure is the disk representation,
not float64.**

## Phase 6h: positive control for 6g - and the novelty claim falls (2026-11-05)

Script: experiments/phase6h_blasius_control.py; construction in
src/compass/embedding/blasius.py (tests/test_blasius.py); new router
`greedy_strict` (textbook memoryless: strictly closer neighbor or fail).
Results: results/phase6h_blasius_control.csv, results/phase6h_blasius_displacement.csv.

**Representation probe.** The exact (1000-bit) adaptive embedding of as-caida
reaches hyperbolic radius **54.0**. A float64 Poincare-disk point cannot exceed
2*atanh(1 - 2^-53) ~ 37.4; 6,844 nodes lie beyond that and 23,956/26,475 beyond 6g's
clamp (~28.3). Blasius store native polar (r, theta) doubles, which hold r = 54
exactly. So 6g measured the disk, not their method.

**Constructions.** (a) Mobius-disk build in mpmath at P bits -> polar -> rounded to
doubles (P = 1000 ~ their 300-digit MPFR protocol); (b) **native polar build in plain
float64** with cancellation-free placement formulas (cosh r_c = cosh(r_u - tau) +
2 sinh r_u sinh tau cos^2(psi/2); dtheta and the back-angle via atan2 forms - see
module docstring) and stable ideal-polygon radius ell(m) = -ln tan(pi/2m). Test: polar
and disk builds agree to 1e-60 at 300 bits. Navigation for polar coords: float64
cosh d = cosh(r1 - r2) + 2 sinh r1 sinh r2 sin^2(dtheta/2), compared directly.

**Results (as-caida, 300 queries seed 42; strict / greedy / bi success, stretch):**

| embedding | strict | greedy | bi | stretch (greedy) |
|---|---|---|---|---|
| exact-hp (1000-bit build AND routing) | 100% | 100% | - | 1.087 |
| disk 1000 bits -> f64 polar (their protocol) | 100% | 100% | 100% | 1.087 |
| disk 80-256 bits -> f64 | 100% | 100% | 100% | 1.087 |
| disk 64 bits -> f64 | 99.7% | 99.7% | 100% | 1.087 |
| disk 53 bits -> f64 (9,719 clamped) | 94.7% | 99.0% | 100% | 1.092 |
| **polar float64, no extended precision anywhere** | **100%** | **100%** | **100%** | **1.087** |
| 6g float64 Poincare disk | 61.7% | 82.0% | 91.3% | 1.170 |
| ours: s3d-ada (float64 Poincare ball) | 100% | 100% | 100% | 1.092 |

Fresh confirmation (2,000 queries, seed 43): disk1000->f64 and polar-f64 both
**2,000/2,000 strict**, stretch 1.110 (bi 1.066). McNemar: polar-f64 beats 6g's disk
115/0 strict (p=5e-35); polar-f64 vs s3d-ada and vs their protocol: zero discordant
pairs.

**Positive control passed.** Exact build + exact routing = 100% strict, as their Thm
3.1 guarantees; double-rounded stretch 1.087 (300 q) / 1.110 (2,000 q) brackets their
published 1.098. The re-implementation is faithful.

**What this kills.** The surviving-novelty item "float64 end-to-end *including
construction*" (Blasius close read; 6d/6e framing; literature-sweep verdict) is
**false as a differentiator**: their 2D method needs no MPFR if built in polar
coordinates with stable formulas - same 100%, same stretch, 128 bits/node vs our 192.
Even the Mobius-disk route needs only ~80 bits, not 300 digits. The 2D->3D->5D
"dimension ladder" (6c/6d) was, at least in part, compensating for the Poincare-ball
float64 radius cap (~37), not a fundamental float64 limit: dimension buys angular room
inside a capped ball, while polar removes the cap. Positioning implication: the
precision problem Blasius call "rather unsatisfying" has a representation fix
(this phase), alongside Eppstein-Goodrich's (custom bits) - not a dimension fix.
Check before any claim: numerical-stability work in hyperbolic ML (e.g. Mishne et al.
2023 on Poincare vs Lorentz float64 limits; Yu & De Sa 2019 tiling models) likely
already documents the ~38 radius cap.

**Side observation.** Rounding to doubles displaces nodes by up to ~22 hyperbolic
units (p99 3.7; 7,433 nodes > 1e-3) - theta resolution ~1e-16 cannot separate
siblings at r ~ 50 - yet strict greedy stays at 100%. Large coordinate error is
compatible with perfect delivery; worth understanding (likely leaves of the fan-out-
2,181 hub, where only the destination's own coordinate matters).

**Open, now first in line:** does float64 polar also move the *depth* wall (~50 BFS
levels in the Poincare ball, 6c)? Run polar-f64 on tree4k (depth 115) and on Athens
(depth 76, undirected control from 6f). If the depth wall is also a ball artifact,
6c's two-wall map must be restated as a Poincare-ball property.

## Phase 6i: float64 polar and the depth wall - moved, not broken; the wall is a *radius* (2026-11-05)

Script: experiments/phase6i_polar_depth.py (results/phase6i_polar_depth.csv);
diagnostic experiments/diag_phase6i_descent.py. 6c's random trees (seed 42) + Athens
(undirected control and directed), 300 queries each, Blasius adaptive embedding.

| graph (BFS depth, max r) | exact-hp strict | polar-f64 strict / greedy / bi | s3d ball strict / greedy / bi |
|---|---|---|---|
| tree1k (50, 60) | 100% | 91.7 / 91.7 / 99.7 | 40.7 / 50.7 / 62.0 |
| tree4k (115, 142) | 100% | 31.3 / 32.0 / 85.3 | 9.0 / 9.3 / 9.3 |
| tree16k (178, 212) | 100% | 9.3 / 9.3 / 64.7 | 1.7 / 1.7 / 1.7 |
| tree64k (453, 539) | 100% | 2.0 / 2.7 / 33.3 | 0 / 0 / 0.3 |
| Athens undirected (86, 97) | 100% | 51.0 / 57.0 / 97.0 | 2.0 / 7.7 / 14.3 |
| Athens directed | **1.7%** | 0 / 3.0 / 11.3 | 0.7 / 2.3 / 6.0 |

hp->f64 (their protocol) = polar-f64 within noise everywhere (largest split 3/6, p=0.5):
construction precision is irrelevant; the coordinate representation is the wall.
polar-f64 beats the ball on every undirected graph and protocol (e.g. Athens-und
strict 151/4 p=1e-39, bi 251/3 p=2e-70; tree4k bi 230/2 p=8e-66).

**Prediction scorecard.** Recorded: "polar does not break the depth wall; the ball's
radius cap reappears as angular resolution; wall at similar or lower depth."
Mechanism RIGHT, location WRONG. A wall remains (strict 92 -> 31 -> 9 -> 2% with depth)
but it sits much deeper than the ball's, and bidirectional rescues most of it.

**Mechanism (diagnostic).** Classifying stuck nodes against the tree path
s -> LCA -> t: 0 failures on the true descent leg; 181/206 (tree4k) and 143/147
(Athens-und) are *off-path* - the walker descended into the wrong subtree. The wrong
turn (deepest common ancestor of stuck node and target) sits at radius p10/median
36.6-38.4 / 41.6 on both graphs; LCAs are at the root (median depth 0-1). So the wall
is a **radius, r* ~ 53 ln 2 ~ 37**, in BOTH representations: the ball cannot store
points past it (everything collapses), while polar stores them but cannot resolve
sibling directions past it (theta separation ~e^-r < 2^-53), so only routes that must
choose between children of a fork beyond r* fail. Depth wall = r* / (edge length per
level) - which is why it looked "dimension-independent" in 6c and why polar fails
gracefully instead of collapsing. Consistent with Blasius Fig 6 (doubles fail once max
radius exceeds ~50) and Sala's precision bound; we now locate it per-fork.

**Why bidirectional rescues it.** The wrong-turn fork is by construction an ancestor
of the target, and the forward walker has passed through it. The backward walker
starts at t and *ascends* - ascent never needs fine angles - so it reaches the fork
and meets the forward trace. bi fails only when ascent itself is unreliable or both
walkers wrong-turn: Athens-und 51 -> 97%, tree4k 31 -> 85%, tree16k 9 -> 65%.

**Correction to 6f (Athens directed).** With exact precision the directed Athens
embedding delivers 1.7% strict vs 100% undirected: directedness alone kills the tree
guarantee (tree edges not traversable both ways). 6f's "depth wall is the binding
cause, directedness a further 2-3x" was an artifact of measuring in the ball, where
both causes were saturated; the exact control shows directedness is binding on its
own, and the depth wall is a separate cause visible only once direction is removed.

**Implications for the writeup question.** (1) The 3D/dimension lever is a property of
the Poincare ball; in polar, 2D already clears CAIDA. (2) The obvious engineering fix
is more bits per angle (double-double theta should push r* to ~74) - i.e. Sala's
bits-vs-radius tradeoff and Eppstein-Goodrich's representation answer, not a new
idea. (3) What looks new: the per-fork localization of the wall (r* ~ 37 in both
representations, exact-precision controls), and bidirectional greedy as a protocol-
level rescue with a clean mechanism (ascent is precision-robust). Caveat: bi is not
memoryless - meeting detection needs per-node traces or equivalent state.

## Phase 7a: a neural network whose synapses are greedy routes - routing stats (2026-12-11)

Script: experiments/phase7a_neural_overlay.py (results/phase7a_neural_overlay.csv,
results/phase7a_point_addressing.csv). **Idea (user):** a network of devices that *is*
a neural network - no routing tables; each device knows only its neighbours'
coordinates; a synapse is stored presynaptically as (target address, weight) and a
spike reaches it by memoryless strict greedy. Rewiring = changing one stored address.

**Setup.** 1,000 devices x 10 neurons = 10k neurons, fan-out 100 = 1M synapses.
s3d-ada embedding (6e config, float64 ball). Substrates: `mesh` = 2D random geometric
graph (deg 9.4, diameter 33, max radius 27.1); `hk` = Holme-Kim hk1k (deg 4.0, max 114,
diameter 8, max radius 12.2). Wiring: `random` (uniform targets) or `local` (target
device p ~ exp(-hops/1.5)). Vectorized router (strict greedy is deterministic in
(device, target), so all-sources-to-one-target is exact); asserted equal to
`greedy_strict` on 200 pairs per substrate. Multicast = table-free geometric split:
the packet carries its target list and splits where next hops diverge.

| | mesh/random | mesh/local | hk/random | hk/local |
|---|---|---|---|---|
| delivery (1M synapses; all device pairs) | 100% | 100% | 100% | 100% |
| stretch (device pairs) | 1.32 | 1.32 | 1.11 | 1.11 |
| hops mean / p99 | 16.2 / 30 | 4.1 / 21 | 4.6 / 7 | 4.0 / 7 |
| tx per spike unicast -> multicast | 1,618 -> 310 | 409 -> 107 | 455 -> 167 | 401 -> 145 |
| hottest device load / mean (multicast) | 10.8 (root) | 9.0 | 190 (hub, root) | 220 |
| top-1% devices' share of traffic | 8% | 7% | 49% | 54% |
| table entries/device a SpiNNaker-style design needs | 2,295 | 677 | 771 | 607 |
| geometric state/device (floats) | 28 | 28 | 12 | 12 |

**Point addressing.** Synapse target = a *point*, receiver = whoever greedy stops at.
Points displaced delta in {0.05 .. 4} from a random device, and arbitrary points
(uniform direction, radius up to max+2): greedy landed on the **globally nearest
device in 14,000/14,000 trials** on both substrates (excess distance exactly 0).
Empirical only - no proof yet, and the greedy-embedding theorems cover node targets,
not points. *[7b correction: this end-to-end test is weak - a jittered, provably
non-Delaunay control also scores 2,000/2,000, because uniform-radius points mostly
land in large far-out leaf cells. The property is known (Sarkar 2011) and was
re-verified properly in 7b.]*

**Hotspot attribution.** All-pairs unicast load max/mean, greedy vs shortest-path
(betweenness): mesh 26.7 vs 7.6, hk 144.7 vs 92.2. On the mesh the hotspot is the
embedding's (tree root at radius 0); on hk the hub is a bottleneck under any routing,
greedy makes it ~1.6x worse.

**Findings.**
1. The substrate works: 100% delivery, routing state ~30x-100x smaller than
   table-based multicast, and multicast for free (64-81% fewer transmissions).
2. Point addressing turns the address space into a continuous parameter: neurons own
   Voronoi cells, and a synapse can be moved (learned) anywhere with zero state change
   outside the presynaptic device. *[Prior-art check, below: the geometry is known -
   Sarkar 2011 / Kleinberg 2007. What has no precedent found is the use: learned
   point-addresses as synapses on a physical greedy-routed substrate.]*
3. Cost: the spanning-tree root concentrates traffic (mesh 3.5x worse than shortest
   paths). Candidate fixes: several embeddings with different roots (choose per
   synapse), bidirectional (not memoryless), or rooting at the best-connected device.
4. Latency on meshes is the practical limit (16 hops random wiring; local wiring 4).

**Open, first in line:** (a) prove or break "greedy to a point reaches the nearest
node" for Sarkar/Blasius embeddings (try deeper trees, Athens, 2D polar-f64,
precision near the wall); (b) learning by moving target points; (c) multi-root load
balancing. *[(a) resolved by prior art + 7b.]*

### Prior art for point addressing (literature check, 2026-12-11)

- **Equivalence.** Greedy to *any point* reaches the nearest node iff the graph
  contains the Delaunay graph of the embedded nodes (triangle inequality at the exit
  point of the Voronoi cell; the converse by a point just across a missing Voronoi
  facet). Euclidean version published: arXiv 0903.5208 (Delaunay containment is
  necessary and sufficient for greedy routing).
- **Sarkar, "Low Distortion Delaunay Embedding of Trees in Hyperbolic Plane", GD 2011**:
  any tree can be embedded in H^2 so its Delaunay graph *is* the tree; notes this
  implies guaranteed greedy routing and MST realization.
- **De Sa, Gu, Re, Sala, ICML 2018** (already cited in the Sala positioning): Sarkar's
  construction is Delaunay - Voronoi cells touch only for tree neighbours; extended
  to H^n.
- **Kleinberg 2007** (Geographic Routing Using Hyperbolic Space): DHT by hashing keys to
  points and greedy-routing to them; Theorem 3: a unique stopping node for all points
  outside a measure-zero set.
- Nothing found using *learned / moving* point-addresses as synapses over a physical
  greedy-routed network. Nearest: Spatial SNNs (Landsmeer et al. 2025, learned
  Euclidean positions -> delays, no routing substrate), Resonant Sparse Geometry
  Networks (arXiv 2601.18064, learned hyperbolic node positions, no substrate),
  Serpen 2025 (WSN motes as ANN hardware, conventional addressing).

## Phase 7b: is s3d-ada Delaunay? - yes, up to the float64 radius clamp (2026-12-11)

Script: experiments/phase7b_delaunay_check.py (results/phase7b_delaunay_check.csv).
Question: Sarkar's theorem covers fixed-length 2D (and De Sa's H^n) constructions;
does our adaptive-length 3D variant keep the property?

**Test.** Delaunay(tree) <=> every node's *tree-local cell* L(v) (closer to v than to
its tree neighbours) equals its Voronoi cell. Sample points in L(v) and check v is
globally nearest. Samplers per node: radial (log-uniform distance 0.01-30, uniform
direction) and bisector (points on each tree edge's perpendicular bisector, slid
sideways 0.01-30 - the boundaries where a non-tree cell would have to touch). Plus
tree-edges-only greedy to 2,000 random points. Controls: s3d-fix, and s3d-ada with
every node jittered 0.3 (must fail, or the test is vacuous).

**Measurement bug caught first.** The expanded |y|^2 - 2y.x + |x|^2 form cancels
near the rim (d2 ~ 1 - |x|^2 ~ 1e-12): first run showed spurious s3d-ada violations
(mesh1k 100 nodes, hk32k 30) with relative gap exactly 1.0 (distance computed as 0).
Direct differences remove all of them. Same lesson as 6g/6h: at the rim, the formula
is part of the experiment.

| graph (max r) | embedding | in-cell points tested | violations | nodes w/ violation | tree-greedy to points |
|---|---|---|---|---|---|
| mesh1k (27.1) | **s3d-ada** | 392k | **0** | 0 | 2000/2000 |
| mesh1k (24.8) | s3d-fix | 402k | 9,089 | 337 | 1639/2000 |
| mesh1k | jitter 0.3 | 386k | 7,935 | 531 | 2000/2000 |
| hk1k (12.2) | **s3d-ada** | 417k | **0** | 0 | 2000/2000 |
| hk1k (26.4) | s3d-fix | 441k | 0 | 0 | 2000/2000 |
| hk1k | jitter 0.3 | 429k | 4,896 | 305 | 2000/2000 |
| hk32k (22.6) | **s3d-ada** | 168k (2,000 nodes) | **0** | 0 | 2000/2000 |
| hk32k (26.3) | s3d-fix | 177k | 3,366 | 250 | 687/2000 |
| tree4k (28.3 = clamp) | s3d-ada | 1.12M | 420,952 | 3,385 | 277/2000 |
| tree4k (16.1) | s3d-fix | 1.19M | 405,444 | 3,844 | 25/2000 |

**Findings.**
1. **s3d-ada is Delaunay on every graph that fits the float64 ball**: 0 violations in
   ~980k in-cell points (mesh1k, hk1k, hk32k), boundaries included. Adaptive edge
   lengths preserve Sarkar's property in 3D - expected (edges are at least as long as
   separation needs) but now checked, with a control that proves the test can fail.
2. **tree4k breaks it at the radius clamp**: every s3d-ada violation has its node at
   r 24.1-28.3 (median 28.3 = the 1 - 1e-12 clamp), intruders typically ~26 tree
   levels away. Not geometry - the depth wall (6c/6i): depth 115 needs more radius
   than the ball can store. Polar or extended precision is the known fix.
3. **s3d-fix fails geometrically**, from r ~ 0 on tree4k (tau = 30/depth = 0.26, too
   short to separate anything) and at starved hubs on mesh1k/hk32k. Exactly Sarkar's
   condition: the property needs edges long enough for each fan-out. hk1k s3d-fix
   passes because its shallow depth affords long fixed edges.
4. **7a's 14k/14k evidence was weak**: the jittered control fails the cell test at 305-531
   nodes yet still scores 2,000/2,000 on random-point greedy. Random points almost
   never land near the faulty boundaries. Cell-boundary sampling is the real test.

**Consequence for the neural overlay.** Point addressing is a *guarantee* on s3d-ada
within the radius budget (~28 in the ball), not an empirical regularity: any synapse
target point is delivered to the device whose Voronoi cell contains it. Deep device
networks (BFS depth >> ~50) need the polar representation (6i) before this holds.

## Phase 7c: learning by moving synapse target points (2026-12-12)

Script: experiments/phase7c_point_learning.py (results/phase7c_point_learning.csv,
per-seed phase7c_seed*.csv). Substrate: mesh1k s3d-ada (Delaunay per 7b), 10 neurons
per device, each neuron 0.05 from its device (sub-cells). Synapse = (point, weight)
at the sender; delivery = Voronoi device, then its nearest local neuron.

**Task.** 200 cell assemblies (~50 neurons) to be discovered from activity: each step
one assembly is cued (60% of members fire) plus 0.3% background noise. Hebbian:
both fire -> w += 0.1; sender fires alone -> w -= 0.025. Every 50 steps synapses with
w < 0.05 are moved and reset to 0.15. Fan-out K = 20 (chance of a mate ~0.5%, so
weights-only *cannot* find assemblies - the realistic sparse-bandwidth regime).
Assemblies `random` (scattered) or `spatial` (all neurons on a k-means cluster of
physically adjacent mesh devices). 10k steps, 3 seeds (sd <= 0.01 everywhere).

Move rules: fixed (none), random (jump to a uniformly random neuron = standard
synaptic turnover), drift (random geometric step of one median edge, 5.1), copy (jump
to the address of a neuron that recently spiked into the sender while it fired -
the address rides in the packet; 16-slot buffer, skip existing targets), toward
(halfway along the geodesic to that address), dense (fixed, K = 200 reference).

| condition | mates (rand / spatial) | completion AUC (rand / spatial) |
|---|---|---|
| fixed K=20 | 0.5% / 0.6% | 0.515 / 0.517 |
| dense K=200 (10x budget) | 0.5% / 0.6% | 0.623 / 0.633 |
| random turnover | 4.3% / 5.1% | 0.604 / 0.600 |
| drift (geometric) | 0.8% / 0.7% | 0.508 / 0.504 |
| toward (geometric) | 4.3% / 9.9% | 0.522 / 0.537 |
| **copy (address from packet)** | **14.0% / 16.0%** | **0.677 / 0.673** |

(AUC: cue 30% of an assembly, rank all other neurons by summed weight from the cue.
Still rising at 10k steps for copy and random - not converged.)

**Findings.**
1. **Rewiring wins; geometry doesn't.** copy reaches 28-32x chance mates and beats a
   fixed network with 10x the synapses (AUC 0.677 vs 0.623). It needs only that any
   address be instantly valid - which is exactly what point addressing gives for free.
2. **Continuous geometric moves fail, for a structural reason.** Hyperbolic space here
   is tree-shaped:
   - *toward*: the geodesic between two far points passes near their common ancestor,
     so halfway points land on near-root cells. Probe (spatial, seed 1): the top 1% of
     neurons receive 68% of all synapses, 68% of neurons receive none; hot receivers
     sit at median radius 5.9 vs 13.8 overall. More mates (9.9%) but completion
     drops below plain random turnover.
   - *drift*: a random step goes mostly outward (volume grows toward the boundary),
     i.e. down into the same subtree / leaf cell - re-sampling the same few
     receivers instead of exploring. Below random turnover; near chance.
   Interpolating between addresses means "go up the tree"; perturbing one means
   "go down it". Neither tracks activity correlation.
3. **Spatial locality doesn't rescue geometry** - spatial assemblies help toward's mate
   count (9.9% vs 4.3%) but tree/hyperbolic proximity is not physical proximity
   (mesh neighbours can sit in different subtrees), and the root pile-up dominates.
4. **Cost comparison that matters.** copy made ~10 moves per synapse (~2M rewires).
   Each is one stored address here; a table-based multicast design would rewrite
   entries along each path (~16 hops on this mesh), i.e. tens of millions of table
   updates. That - not geometric learning - is the substrate's value.

**Revised claim.** The geometry is for *routing*; learning should treat point
addresses as opaque, freely rewritable labels and get candidates from traffic
(co-firing senders). "Learning by moving points" in the continuous sense is
falsified on this setup. Open: copy not converged (run longer); a learning rule that
uses geometry *without* interpolation (e.g. sample a co-firing sender's tree
neighbours = its siblings/children cells) only helps if assemblies are tree-local,
which is a property of the embedding, not of the task.

## Phase 7d: the 7c winner run long - plateau check (2026-12-12)

Script: experiments/phase7d_long_run.py (results/phase7d_long_run.csv, 2 seeds x 50k
steps; results/phase7d_plateau_{random,spatial}.csv, copy only, 1 seed x 150k).
Same task and parameters as 7c.

| step | copy mates (rand / spatial) | copy AUC | random-turnover mates | random AUC | dense K=200 AUC |
|---|---|---|---|---|---|
| 10k | 14.1% / 15.9% | 0.680 / 0.673 | 4.3% / 5.2% | 0.608 / 0.608 | 0.630 / 0.619 |
| 25k | 28.7% / 31.8% | 0.811 / 0.811 | 9.6% / 11.4% | 0.710 / 0.717 | 0.628 / 0.622 |
| 50k | 44.6% / 48.1% | 0.916 / 0.882 | 17.7% / 20.8% | 0.821 / 0.808 | 0.632 / 0.620 |
| 100k* | 64.0% / 67.3% | 0.974 / 0.960 | - | - | - |
| 150k* | 75.5% / 77.6% | 0.987 / 0.973 | - | - | - |

(* single 150k-step run per task; seed sd at 50k <= 0.01 AUC.)

**Findings.**
1. **Functionally saturated by ~100k steps** (completion AUC 0.96-0.99); structurally
   still climbing at 150k (76-78% of synapses on assembly mates, out of a possible
   100% - 20 synapses vs 49 mates). No hard ceiling seen. A saturating-exponential fit
   to the 25k/50k points predicted a ~64% plateau - wrong; it passed that at 100k.
2. **Random turnover is not hopeless, just slow**: mates grow ~linearly (~1.7% per 5k
   steps) by selection alone; AUC 0.82 at 50k. copy reaches the same AUC at ~25k
   (~2x faster) and has 2.5x the mates at 50k.
3. **Fixed wiring stays flat** whatever its budget (dense K=200: AUC ~0.63 throughout):
   the gain is entirely from rewiring.
4. Spatial vs random assemblies make no material difference to copy - consistent
   with 7c: the rule never looks at geometry.

**Scale note.** 150k steps = ~750 cue presentations per assembly. Every one of the
~80 moves per synapse is a single stored-address write on the sender.

## Phase 7e: learning with every spike routed - latency and packets (2026-12-12)

Script: experiments/phase7e_routed_learning.py (results/phase7e_routed_learning.csv).
Same task/parameters as 7c-7d, 30k steps, 1 seed. Every synapse now carries its
real strict-greedy path to its target point (vectorized router; landing asserted
equal to the Voronoi device for all 200k initial synapses; multicast counter checked
against a brute-force prefix trie, 0/200 mismatches). Timing: cued neurons fire at a
random tick in [0, Wn/2); a spike arrives after `hops` ticks; it counts as co-firing
only if the receiver fired *and* the spike arrived before tick Wn, otherwise it is
depressed like a miss. Packets: table-free multicast snapshot every 5k steps.
Sanity: Wn = inf reproduces 7d at 30k (copy AUC 0.853 vs 0.847).

| assemblies | Wn (ticks) | copy AUC | random-turnover AUC | copy mates | mate-synapse hops | late co-firings (copy) | tx/spike copy (unicast 323) |
|---|---|---|---|---|---|---|---|
| scattered | inf | 0.853 | 0.735 | 32.7% | 16.2 | 0% | 115 |
| scattered | 32 | 0.806 | 0.677 | 31.1% | 15.2 | 14% | 112 |
| scattered | 16 | 0.641 | 0.562 | 16.9% | 9.4 | 35% | 114 |
| scattered | 8 | 0.557 | 0.522 | 7.7% | 5.9 | 53% | 120 |
| spatial | inf | 0.808 | 0.723 | 36.2% | 1.0 | 0% | 97 |
| spatial | 32 | 0.828 | 0.720 | 36.5% | 1.0 | 1% | 96 |
| spatial | 16 | 0.836 | 0.717 | 39.3% | 1.0 | 4% | 94 |
| spatial | 8 | 0.855 | 0.745 | 39.7% | 1.0 | 5% | 94 |

(mesh1k random-wiring paths: mean 16.2 hops, max 37. Hottest device ~19-20x mean
forwarding load in every run - the 7a root hotspot, unchanged by learning.)

**Findings.**
1. **Latency turns the network into a locality-biased learner.** With scattered
   assemblies, learning degrades as the window shrinks below ~2x the mean path
   (Wn 32: -0.05 AUC; Wn 16: -0.21; Wn 8: near chance). What survives is the short
   end: mate synapses kept by learning average 9.4 hops at Wn 16 and 5.9 at Wn 8,
   vs 16.2 with no latency. Late arrivals are depressed and pruned, so the network
   only learns correlations that are near in *hop* distance.
2. **Spatially local correlations are immune.** Spatial-assembly mates sit ~1 hop away
   (same or adjacent device - greedy hops track physical proximity at this cluster
   size), so even Wn 8 loses nothing (0.855, single seed; differences across windows
   are within noise). This is the regime the hardware fits: sensor-style networks
   where what fires together is physically close.
3. **copy stays ahead of random turnover in every cell** (+0.04 to +0.12 AUC).
4. **Packets.** Multicast cuts the unicast cost (323 hop-transmissions per spike at
   K = 20) to 94-129. Learning local wiring lowers it further (spatial copy 94-97 vs
   random turnover 119). The root hotspot (~20x mean load) is untouched - load
   balancing is still open (7a finding 3).

**Design rule.** Presentation window (how long a pattern is held, in units of per-hop
latency) must exceed ~2x the typical path length, or only short-range correlations
are learnable. At ~1 ms/hop on a wireless mesh, 16-hop paths need >= ~32 ms windows.

## Phase 7f: several embeddings rooted at different devices (2026-12-12)

Script: experiments/phase7f_multi_embedding.py (results/phase7f_multi_embedding.csv).
k s3d-ada embeddings of the same device graph, each the BFS tree from a different
root (centre, then farthest-point among central devices; candidates whose embedding
exceeds radius 27.5 rejected - a first run without that check took two roots at the
28.3 clamp and showed 1 and 5 Delaunay violations). All 8 kept embeddings: 100%
greedy delivery, 0 Delaunay violations (7b sampler, ~130k in-cell points each).
A packet carries its embedding id; forwarding stays memoryless strict greedy.
Per-synapse choice: `best` (fewest hops) or `random`.

Uniform all-pairs traffic (hot/mean = hottest device's send load over mean;
shortest-path routing reference: mesh1k 7.6, hk1k 92.2):

| graph | k | policy | mean hops | stretch | hot/mean | multicast tx/spike (K=20) | state floats/device |
|---|---|---|---|---|---|---|---|
| mesh1k | 1 | - | 16.2 | 1.32 | 26.7 | 129 | 28 |
| mesh1k | 2 | best | 14.8 | 1.19 | 16.2 | 135 | 57 |
| mesh1k | 3 | best | 14.5 | 1.15 | 12.4 | 150 | 85 |
| mesh1k | 4 | best | 14.4 | 1.14 | 11.8 | 159 | 113 |
| mesh1k | 4 | random | 16.2 | 1.33 | 15.9 | 197 | 113 |
| hk1k | 1 | - | 4.56 | 1.11 | 144.7 | 47 | 12 |
| hk1k | 4 | best | 4.24 | 1.03 | 98.4 | 57 | 48 |
| hk1k | 4 | random | 5.19 | 1.27 | 60.2 | 72 | 48 |

Local traffic (7a wiring, p ~ exp(-hops/1.5)), mesh1k hot/mean: k=1 10.7 -> k=2 best
5.4 -> k=4 best 5.5.

**Findings.**
1. **The mesh hotspot more than halves** with best-of-k: 26.7 -> 16.2 (k=2) -> 11.8
   (k=4); still above shortest-path routing (7.6). Under local traffic it halves at
   k=2 and then stops improving. Returns diminish fast after k = 2-3.
2. **Paths shorten only modestly**: mean hops -11% (16.2 -> 14.4), stretch 1.32 -> 1.14,
   p99 30 -> 27. Not enough to move 7e's latency rule much (window >= ~2x path).
3. **Multicast pays for it**: splitting a spike's targets across embeddings breaks
   shared prefixes, so transmissions per spike rise 129 -> 159 (+23%) at k=4 best
   while unicast hop totals fall 323 -> 287. Random choice is worse on every axis
   on the mesh.
4. **Scale-free: the hub is the bottleneck, not the root.** best-of-4 only brings the
   hub down to roughly the shortest-path level (98 vs 92). Random choice gets *below*
   shortest paths (60) by routing around the hub at stretch 1.27 - a real trade, but
   hub-bound graphs need explicit load-aware choice, not more trees.

**Recommendation.** k = 2 best-of is the sweet spot on meshes: hotspot -40%,
hops -9%, multicast +5%, state x2. Beyond that it's mostly cost.

## Phase 7g: self-repair - devices fail, nothing is re-embedded (2026-12-12)

Script: experiments/phase7g_self_repair.py (results/phase7g_routing.csv,
results/phase7g_learning.csv). mesh1k s3d-ada; dead devices are removed, survivors
keep their coordinates and forward by strict greedy over live neighbours only. A
spike always stops somewhere (a local minimum); the "right" place is the nearest
*live* device to its target point (the dead cell absorbed by its neighbours).

**Part A - routing alone breaks fast** (random wiring, K = 20, 3 reps each):

| failure | correct delivery | ...to a live target | wrong live device | no path |
|---|---|---|---|---|
| none | 100% | 100% | 0 | 0 |
| random 5% | 61% | 62% | 39% | 0 |
| random 10% | 43% | 44% | 56% | 0.8% |
| random 20% | 20% | 21% | 79% | 1.6% |
| random 30% | 9% | 10% | 85% | 5.6% |
| region 10% (one physical patch) | 30% | 31% | 70% | 0 |
| root 5% (devices nearest the tree root) | 30% | 30% | 70% | 0.3% |

Synapses to *live* targets fail almost as often as those to dead ones: a hole in
the spanning tree creates local minima for routes passing anywhere near it, and
the tree root region is the worst place for a hole. Greedy tree embeddings are
brittle to churn - consistent with their guarantee resting on the spanning tree.

**Part B - learning heals anyway.** Spatial assemblies, copy rule, 7e timing
(window 16), 30k steps of training, then failure, then 20k steps under:
copy (keep learning), frozen, oracle (copy + perfect instant re-routing to the
absorbed-Voronoi owner), none (no failure: continued training alone). AUC uses fixed
cues over all surviving assemblies (a 50-group random sample had ~0.03 eval noise;
fixed before the final run).

| failure | right after | +20k copy | +20k oracle | +20k none | frozen |
|---|---|---|---|---|---|
| random 10% | 0.823 | 0.897 | 0.895 | 0.900 | 0.823 |
| random 30% | 0.797 | 0.877 | 0.889 | 0.900 | 0.797 |
| region 10% | 0.832 | 0.900 | 0.901 | 0.900 | 0.832 |
| root 5% | 0.838 | 0.903 | 0.901 | 0.900 | 0.838 |

(pre-failure 0.837; assemblies surviving: 195 / 170 / 183 / 188 of 200)

Why it heals: misdelivery hits the wrong synapses. Right after failure, of
synapses whose target is alive:

| failure | learned (mate) synapses misdelivered | other synapses misdelivered |
|---|---|---|
| random 10% | 0.6% | 55% |
| random 30% | 2.7% | 90% |
| region 10% | 0.2% | 68% |
| root 5% | 0.2% | 68% |

Learned synapses average ~1 hop (0.93-0.98), so the routes that carry the learned
function rarely cross a hole. The long, mostly useless synapses get scrambled, and
those are exactly what the copy rule prunes and rewires anyway.

**Findings.**
1. **No-re-embedding self-repair works in the local regime**: copy-rule recovery tracks
   the no-failure control within 0.003 AUC at <= 10% failures (any pattern, root
   included) and within 0.023 at 30% random. Perfect re-routing (oracle) buys at most
   0.012 over plain greedy - routing repair is nearly worthless here.
2. **Routing itself is not self-healing**: 5% random failures misdeliver ~40% of all
   synapses. Anything that needs *long* synapses (scattered correlations, 7e) would not
   heal without re-embedding.
3. **Learning, not geometry, does the repair**; frozen networks keep their post-failure
   deficit forever.
4. Caveat: only the spatial-assembly regime tested; long-range-wiring recovery is
   implied to fail by Part A but not measured. Single seed per case.

**Honest summary of the 7a-7g arc.** What's distinctive vs SpiNNaker (which already
has the copy rule as "last neuron" partner selection, Bogdan et al. 2018): runtime
any-to-any rewiring with no routing state on an irregular network, and graceful
degradation under device loss *for locally wired networks* without rebuilding
anything. The regime is narrow and specific: sensor-style networks whose
correlations are physically local.

## Phase 7h: packet size - target coordinates in headers (2026-12-12)

Script: experiments/phase7h_packet_size.py (results/phase7h_packet_size.csv).
Table-free multicast carries every target's address; each branch carries only its
own targets. Cost = bits x hops per spike: sum over transmissions of 32-bit header +
(targets on that branch) x address bits, vs SpiNNaker-style AER (40 bits per
transmission, fan-out in routing tables) *on the same tree*. A quantized address
counts as correct only if greedy on the quantized point reaches the right device
and the device picks the right local neuron (0.05 sub-cell). K = 20.

Smallest lossless encoding and its cost:

| graph (max r) | encoding | bits/target | bit-hops vs AER, random wiring | local wiring |
|---|---|---|---|---|
| mesh1k (27.1) | float64 (baseline) | 192 | x12.9 | x9.6 |
| mesh1k | float32 | 96 | **fails** (61% correct) | fails |
| mesh1k | fixed-point 44 bits/axis | 132 | 99.96% correct | 99.97% |
| mesh1k | **fixed-point 48 bits/axis** | **144** | **x9.8** | **x7.4** |
| hk1k (12.2) | **float32 / fixed-32** | **96** | **x5.4** | **x5.5** |
| mesh1k | tree-path label (hypothetical) | ~30 | x2.7 | x2.2 |
| hk1k | tree-path label (hypothetical) | ~22 | x1.9 | x1.9 |

**Findings.**
1. **Bits per coordinate scale with depth.** Fixed-point with b bits per axis starts
   failing at targets of radius ~0.45b-0.6b (b = 24: from r 10.4; 32: 16.4; 40: 23.3;
   44: 26.0), as expected: a Poincare coordinate at radius r needs ~r/ln 2 bits to
   resolve 1 - |x| ~ e^-r, plus a few for the sub-cell offset. float32 fails on the
   mesh (from r 12.2) and is fine on shallow hk1k.
2. **Coordinate headers cost ~5-10x AER's bit-hops** (lossless: x7.4-9.8 on the mesh,
   x5.4 on hk1k). Not fatal, but on radio links where energy per bit dominates it is a
   heavy price for having no routing tables. It is also generous to us: a table-based
   system would use shortest-path trees (7a stretch 1.32), not our greedy tree.
3. **Frame size matters too.** The packet leaving the source carries all K targets:
   20 x 144 + 32 bits = 364 bytes on the mesh, which overflows an IEEE 802.15.4
   frame (127 bytes) and needs fragmentation; 20 x 30-bit path labels would be ~79
   bytes.
4. **The fix is an address format, not a different design.** Coordinates are a
   wasteful encoding of a tree position; a tree-path label carries ~30 bits (mesh) /
   ~22 (hk) and would cut the overhead to ~2-3x AER. It is *not implemented*: routers
   would have to rebuild coordinates from the label, which needs an embedding whose
   per-node sphere codes are locally reproducible (e.g. hash-seeded by node id) -
   today's draw from one sequential RNG. *[7i correction: wrong - `_sphere_points` is
   seeded by (seed, k), so the embedding is already locally reproducible; and a
   decodable label must also carry child counts, so it is ~62-76 bits on the mesh,
   not ~30. See 7i.]*

**Verdict.** Packet size doesn't kill the idea, but at float coordinates it costs
roughly an order of magnitude in bandwidth versus table-based AER. Worth pursuing
only with compact path labels; that, plus the local-wiring regime (7e, 7g), is the
viable design.

## Phase 7i: path labels instead of coordinates (2026-12-12)

Script: experiments/phase7i_path_labels.py (results/phase7i_path_labels.csv).
**Correction to 7h:** s3d-ada is already locally reproducible - `_sphere_points` is
seeded by (seed, k), and a child's position depends only on its parent's position,
its grandparent's (to orient the code), the parent's child count, the child's index,
and the edge length 2*max(ell(tdeg parent), ell(tdeg child)). So a router can replay
the BFS path from the root and rebuild exact coordinates; no embedding change needed.

**Label:** 6-bit depth, then per level gamma(child count + 1) + ceil(log2 count) bits
of child index, the target's own child count (its edge length needs it), and a 4-bit
local neuron index (delivery by index, no sub-cell point). Variant: child counts
Huffman-coded with one table shared by all routers.

| graph | decoded bit-identical | label bits (gamma) | label bits (Huffman) | bit-hops vs AER | vs 7h lossless fixed-point | first packet, K=20 |
|---|---|---|---|---|---|---|
| mesh1k (depth 18) | 1000/1000 | 75.6 (max 129) | 61.8 (max 106) | x5.8 / **x4.9** | x9.8 | 158 B (max 204) |
| hk1k (depth 5) | 1000/1000 | 47.4 (max 72) | 34.0 (max 53) | x3.1 / **x2.5** | x5.4 | 89 B (max 102) |
| hk32k (depth 7) | 2000/2000 sampled | 80.7 (max 119) | 57.5 (max 86) | - | - | - |

Greedy delivery on decoded coordinates: 100% of 200k synapses on both 1k graphs.
Router side: decode = one Mobius step per tree level (Python ~60-190 us/label; a few
us in C, and label prefixes are shared, so a prefix cache would amortize it). Shared
codebook: sphere codes for the fan-outs that occur - 205 floats (mesh1k), 1,469
(hk1k), 15,624 (hk32k), identical on every device and independent of the wiring.

**Findings.**
1. **Labels work and are exact**: bit-identical coordinates, so every 7b-7g guarantee
   carries over unchanged.
2. **They halve the header cost** (mesh x9.8 -> x4.9 AER; hk1k x5.4 -> x2.5), but not
   to the ~2-3x I projected for the mesh: the decodable label must carry each
   ancestor's child count, and counts cost more than the indices (mesh: 33 of 62
   bits after Huffman; indices 19).
3. **Depth is the cost driver.** Shallow scale-free trees get to ~2.5x AER with
   ~100-byte first packets (fits an 802.15.4 frame); the mesh (depth 18) stays ~5x
   with ~160-byte first packets (still needs fragmentation).
4. Remaining levers, untested: bucketing fan-outs (code sizes rounded to powers of 2
   so counts compress to ~1-2 bits - an embedding change, slightly longer edges), and
   shallower trees (more roots, 7f, also shorten labels).

**Verdict on bandwidth.** With labels, table-free routing costs ~2.5x (shallow
graphs) to ~5x (meshes) the bit-hops of table-based AER, in exchange for zero routing
state, runtime any-to-any rewiring, and table-free self-repair (7g).

## Phase 7j: Dodger's object brain on a 196-device eye - failures and cost (2026-12-12)

Script: experiments/phase7j_dodger_distributed.py (results/phase7j_failures.csv,
results/phase7j_cost_s0.csv; needs `jr-solt/dodger` next to this repo, unmodified).
Agent: Dodger's current-best forage brain (ObjectAgent, `--shift learned
--shared-error --chain 0.9 --delay 3`). Device network: one device per patch
position (14x14 = 196), grid layout with jitter, links within distance 1.5 (583
links, ~8-neighbourhood), s3d-ada embedding, BFS tree depth 9.

**Mapping.** Local per device: patch matching, opacity, per-position outcome links.
Routed neighbour messages: object windows (patch types within 3 cells), shift
learning (lit objects within 4 cells). Global, on the spanning tree: move scores,
the shared error, and syncing the shared dictionaries (patch types, object
prototypes, shift kernels - shared by all positions and adapted every frame).
Implemented as delivery masks on the original code: a subclass routes window counts
and shift co-firing through per-pair delivery masks and blanks unusable positions.
Self-test: with all masks on it reproduces ObjectAgent exactly for 8,000 steps; the
harness reproduces Dodger's own train.py run (seed 0: 37.1%/40.2% at 20k, 6.4%/70.7%
at 25k, identical).

**Failure test.** Train to 60k steps, kill devices, run to 100k; score = food caught
- foe hit rate, mean of 80k-100k, 2 seeds (half-spread <= 0.03). `none`: old
coordinates and tree; a device whose tree path to the root is broken is cut off
from every global sum. `repair`: re-embed the live graph, BFS tree from a live sink -
free for this brain, because its state is keyed by grid position, not network
address.

| failure | dead | cut off (none) | score, no repair | score, repair | first 5k after, repair |
|---|---|---|---|---|---|
| none (control) | 0 | 0 | 0.746 | - | - |
| 10% random | 20 | 47.5 | 0.636 | 0.705 | 0.703 |
| 30% random | 59 | 107 | -0.021 (blind) | 0.630 | 0.647 |
| centre 4x4 block | 16 | 180 | 0.019 (blind) | 0.706 | 0.670 |
| left 3 columns | 42 | 1 | 0.729 | 0.709 | 0.732 |
| tree root + nearest, 5% | 10 | 186 | 0.019 (blind) | 0.743 | 0.659 |

(pre-failure, 40k-60k: 0.717; random play ~0)

**Findings.**
1. **With tree repair the agent barely notices**: losing the centre of its eye costs
   0.04, a tenth of the devices 0.04, the tree root 0.00, 30% of devices 0.12. Most of
   the score is back within the first 5k steps (0.65-0.73), the rest by 20k. The brain's position-keyed, shared-dictionary design is
   naturally robust once its global sums reach every live device.
2. **Without repair, the aggregation tree is the single point of failure**, not
   routing: greedy neighbour messages lose <= 1.7% of window links even at 30% dead
   (local routes are short), but any dead tree ancestor cuts a whole subtree out of
   the decision. A root-area or centre failure (the root sits at the centre) blinds
   the agent completely; 30% random failures leave 30 of 196 devices usable.
   Contrast with 7g, where greedy routing (long synapses) was what broke.
3. **The cost is sharing, not spikes** (intact sheet, 2,000 frames, seed 0):

| per frame | messages | bits |
|---|---|---|
| object-window geocasts (r = 3) | 1,918 | 92 kbit |
| shift-learning geocasts (r = 4) | 2,565 | 123 kbit |
| tree reductions (scores, shared error, action) | 390 | 94 kbit |
| dictionary sync (patch types, object prototypes, shift kernels) | - | **12.2 Mbit** |
| lookahead refresh (every 100 frames, amortized) | - | **4.8 Mbit** |
| latency (critical path) | | ~30 hops (window <= 16 + 2 x tree depth 9) |

   ~98% of bandwidth goes to keeping shared weights identical on every device
   (object prototypes are 200-float rows; the merged update set is broadcast down all
   195 tree edges each frame). At ~1 ms/hop the decision latency is ~30 ms, but ~17
   Mbit/frame is far beyond low-power radio (802.15.4: ~250 kbit/s).
4. Greedy detours on short pairs: a radius-3 window can need up to 16 hops on the tree
   embedding (physical distance <= ~3).

**What would make it practical (untested):** sync dictionaries every N frames
instead of every frame (the run should tolerate stale prototypes, since they adapt
slowly), quantize prototype deltas, or drop weight sharing for per-region
dictionaries; replace the single tree with two embeddings/roots (7f) so one dead
ancestor cannot cut off a subtree even without repair.

## Phase 7k: sync Dodger's shared dictionaries rarely - traffic down ~18x, no loss (2026-12-12)

Script: experiments/phase7k_dodger_sync.py (results/phase7k_sync.csv,
results/phase7k_cost.csv; original-control and failed-merge runs kept as
results/phase7k_original_N1_s*.csv, results/phase7k_summerge_N10_s*.csv).
Follow-up to 7j finding 3 (98% of traffic = keeping patch types, object prototypes
and shift kernels identical on all 196 devices every frame).

**Design.** All devices match against the *published* dictionaries; matches are
accumulated per type and merged every N frames. New types are still published
immediately (rare one-row broadcasts). Learning from scratch, Dodger's protocol
(100k steps, score = food caught - foe hit rate over 80k-100k), 2 seeds.

**First attempt failed - merge rule matters.** Summing the per-frame updates
(each computed against the same stale row) overshoots: a type matched in 30 places
moves 0.6 of the way per frame, 6x past its target over 10 frames. With N = 10 the
agent lost all discrimination (score 0.004 / 0.037, catching ~80% of foes). That
version at N = 1 is the original exactly up to rounding (all learned matrices agree
to 1e-12 until a 1e-12 move-score tie flips one decision), so its N = 1 runs serve as
the original reference.

**Count-based merge (decentralisable: only sums and counts travel).** Per type, the
window's matched vectors are summed and counted; the prototype moves toward their
mean by 1 - (1 - lr)^count (each match one EMA step), then is renormalised. Shift
kernels likewise per (move, type) with the co-firing estimate. Updates are captured
exactly from the original code's np.add.at calls (an ndarray subclass logs them), so
nothing else in the brain changes.

| dictionaries synced | score (s0 / s1) | mean | foe hits | food caught |
|---|---|---|---|---|
| original: every frame, per-frame sum | 0.714 / 0.762 | 0.738 | - | - |
| every frame, count merge | 0.773 / 0.763 | 0.768 | 7.9% | 84.7% |
| every 100 frames | 0.747 / 0.756 | 0.752 | 10.1% | 85.3% |
| every 1000 frames | 0.788 / 0.743 | 0.766 | 5.2% | 81.8% |
| every 1000 frames, 8-bit, lookahead every 1000 | 0.788 / 0.744 | 0.766 | 4.8% | 81.4% |

Traffic (bits per frame, measured on 3,000 frames of a trained agent, same sheet as
7j; the union of types changed in a window grows with N, so savings are sublinear):

| sync every | 32-bit | 8-bit |
|---|---|---|
| 1 | 12.1 Mbit | - |
| 10 | 7.5 | 2.0 |
| 100 | 3.5 | 0.91 |
| 1000 | 0.64 | 0.17 |

Total per frame, cheapest setting: dictionary sync 0.17 + lookahead refresh 0.48
(4.8 at every 100 frames, now every 1000) + neighbour geocasts and tree sums 0.31 =
**~0.96 Mbit/frame, down from ~17.3 (~18x)**, at no measurable cost in score.

**Findings.**
1. **The shared dictionaries don't need to be in sync**: merging once every 1,000
   frames (and refreshing the lookahead every 1,000) scores the same as every frame
   (0.766 vs 0.768; seed spread +/-0.02). Prototypes change slowly once grown; what
   decisions need each frame is the per-position value and opacity, which are local.
2. **How updates are merged matters more than how often**: summing stale deltas
   breaks learning at N = 10; a count-based EMA merge is fine at N = 1000.
3. **Remaining floor ~0.3 Mbit/frame** is the per-frame neighbour messages (object
   windows, shift co-firing) and tree sums - the brain's actual per-frame thinking.
   Plus 0.48 of lookahead refresh, which 8-bit values (untested) would cut ~4x. At
   802.15.4 rates (~250 kbit/s) that is still ~1-4 s per frame; at BLE 2M / Wi-Fi rates
   it is real-time-capable.
4. Both dictionary caps (200 patch, 300 object types) are reached in every run, so
   sparse sync doesn't change how many types grow.

## Phase 8: routing-stable consolidation

New series. Parts of the neural overlay talk by sending *addresses* (points in H^3);
each device owns the region where greedy routing stops at it. Phase 8 asks whether a
part can be retrained ("sleep") without moving old inputs across region boundaries.

### Phase 8a: anchoring addresses through "sleep" (2026-12-12)

Code, config and full write-up: `phase8a/` (`run.py`, `config.toml`, `RESULTS.md`).
A device owns its Voronoi cell. Step 0 (go): greedy stops are start-independent on
100% of 30k random points per graph (hk1k, mesh1k). The only exceptions are float64
ties exactly on a boundary. Step 1: an MLP R^64 -> H^3 reaches 98-100% routing
accuracy, but only for target cells at radius <= 7. Deeper cells need ~e^-r output
precision (the 7h/6i depth wall, on the encoder side). Step 2 (3 seeds): after a
sleep with 16 new clusters and shifted old means, no anchor (A) flips 19-48% of
replayed inputs. A distance anchor (B) and a region-margin hinge (C) both stay below
1%. C allows 2-6x more address drift at the same flip rate, and its hinge fires on
~1/3 of replay samples per step. But held-out (non-replayed) old inputs flip more
under a tight hinge (up to 5.8%) than under B (<= 2.5%). New-task cost at
lambda 0.3: C m=0.1 is within 3 points of A in all 4 cells; B in 2 of 4.
Dependency note: torch (CPU wheels) added, with a uv override that keeps
mpmath 1.4.1.

### Phase 8b: closing the protection gap (2026-12-12)

Code, config and full write-up: `phase8b/` (`run.py`, `config.toml`, `report.py`,
`RESULTS.md`). This is 8a's pipeline with 8 seeds, a 95% t-CI and paired deltas, at
shifts 0.75 and 1.0 on hk1k and mesh1k. 8a's region hinge C let held-out (not
replayed) old inputs flip 2.1–5.4%, against B's 1.3–2.1%.
- **Fix:** jittering the replay buffer at cluster scale, x + ε with ε ~ N(0, leaf
  std²) (σ = 1; the requested sweep stopped at 0.5). This cuts held-out flips to
  0.66–1.47%, below B in all 4 cells (paired, significantly in 3), and keeps
  0.82–0.85 of C's drift.
- **Smaller jitter:** σ = 0.1–0.5 helps only gradually (hk 1.0: 5.1 → 3.1%).
- **C+B:** adding B's distance term mostly turns C into B (λ ≥ 0.1: drift 0.16–0.32 × C).
- **C+noise+B:** σ = 1 with λ = 0.01 gives the lowest held-out flips (0.38–1.22%) at
  half the drift freedom.
- **New-task cost, 8a's point 5 redone with CIs:** every anchor costs about 1 of the
  16 new clusters (B −6.1 ± 3.1, C −5.0 ± 2.7, C+noise s=1 −5.2 ± 2.7 points, pooled).
  Costs come in whole clusters, so with 8 seeds the CIs are ±3–7 points per cell.
  8a's "C costs ≤ 3 points" was a 3-seed artefact.
- **Success:** met by C+noise s=1 in 4/4 cells under the "CI not entirely below −3"
  reading. No anchor meets "mean within 3 points" in more than 2 of 4 cells.
- **Numerics:** clean (448 sleep runs, float64, 0 NaN, 0 ties).

### Phase 8c: coarse-to-fine addressing - waypoint chains (2026-12-12)

Code, config and full write-up: `phase8c/` (`run.py`, `config.toml`, `report.py`,
`RESULTS.md`). Setup: 8 seeds × 64 random targets from all depths, on hk1k and mesh1k.
- **Step 0:** 7a's global greedy reaches 100% of devices from every start, using exact
  float64 coordinates. So 8a's r ≤ 7 wall is the encoder's output precision, not
  routing. Perturbing the encoder's output space by a relative error eps shows the
  need: about 1e-4 for r 7–10, and 1e-8 for r 14–18.
- **Contract:** a chain of waypoints along s3d-ada's BFS tree, each within distance
  6 of the previous one, with the address expressed in the previous waypoint's frame.
  K = 3 (hk) and 6 (mesh). Short chains are padded with the origin, which works as
  a stop token.
- **Routing:** leg 1 (a shallow global point) uses 7a's greedy. Later legs carry the
  target through per-edge Lorentz matrices (computed in mpmath, stored as float64).
  - Oracle chains reach 100% of devices, with composition error ≤ 3e-11 over up to
    36 hops.
  - Stretch is 1.12 / 1.37, against 1.10 / 1.25 for global greedy.
  - Carrying leg 1 through local frames too failed: hk reach 96%, because long hub
    edges amplify rounding by ~e^(l+d).
- **Encoder results:**
  - Reachable targets: hk 57% → 100%; mesh 14% → 96% (100% with 3× training).
  - Deep vs shallow accuracy: hk −0.1, mesh +4.5 points.
  - The mesh misses are about 2 whole leaves per seed whose level-1 address went
    unlearned (undertraining). A wrong level is never recovered: 0 of about 2,000
    such inputs were still delivered.
- **Sleep:** 8b's C+noise, applied per level in the waypoint frames.
  - End-to-end held-out flips: 24% → 0.7% (hk) and 58% → 2.2–2.6% (mesh).
  - Per-level flips: < 1% at every level on hk. On mesh, < 1% at levels 2–6 but
    1.3–1.6% at level 1.
  - Shallow-heavy level weights are best; deep-heavy weights are clearly worse
    (mesh level 1: 4.1%).
