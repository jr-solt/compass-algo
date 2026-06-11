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
