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
