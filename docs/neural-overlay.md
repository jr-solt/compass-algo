# A neural network whose synapses are greedy routes

*Application study on top of the compass/S3D hyperbolic embeddings (experiments
Phases 7a-7k, December 2026). Raw per-phase notes, including dead ends and
corrections, are in `graph_routing_experiment_notes.md`.*

## Summary

Take a network of physical devices and make it *be* a neural network. Each device
hosts a few neurons; a synapse is stored on the sending device as a **(target
address, weight)** pair, and a spike reaches its target by **memoryless greedy
forwarding in a hyperbolic embedding** of the device graph. There are no routing
tables anywhere: a device knows only its neighbours' coordinates. Rewiring a synapse
means overwriting one stored address.

On simulated 1,000-device networks (10,000 neurons) this works, within a specific
regime:

- **Routing:** 100% delivery of 1M synapses with ~28 numbers of state per device,
  versus 600-2,300 multicast table entries per device for a SpiNNaker-style design.
  Spikes multicast without tables (64-81% fewer transmissions than unicast).
- **Point addressing is guaranteed:** the adaptive 3D embedding is a Delaunay
  embedding of its spanning tree (verified, 0 violations in ~980k boundary-sampled
  points), so greedy toward *any* point in space ends at the device whose Voronoi
  cell contains it. The underlying theorem is Sarkar's (2011).
- **Learning works by rewiring, not by geometry:** with only 20 synapses per neuron,
  a local rule that points weak synapses at recently co-firing senders reaches
  0.97-0.99 pattern-completion AUC; fixed wiring with 10x the synapses plateaus at
  0.63. Moving addresses continuously through the space fails, for a structural
  reason (the space is tree-shaped).
- **Latency makes it a local learner:** correlations between distant devices are
  lost once the presentation window is under ~2x the typical path length; physically
  local correlations are unaffected.
- **It self-repairs without rebuilding anything:** killing up to 10% of devices
  (at random, in one physical patch, or around the tree root) costs at most 0.003 AUC
  after continued learning, even though greedy routing itself breaks badly under
  failures.
- **Bandwidth is the price:** with compact path labels in the headers, spikes cost
  ~2.5x (shallow scale-free graphs) to ~5x (meshes) the bit-hops of table-based AER.

**Where it fits:** irregular, failure-prone networks of real devices whose
correlations are physically local - sensor meshes, swarms, ad-hoc IoT. **Where it
doesn't:** regular grids (plain grid coordinates already route without tables),
learning long-range associations over high-latency links, and bandwidth-critical
links where 2.5-5x bit-hops is unacceptable.

## 1. The design

**Substrate.** Devices form an arbitrary connected graph. The graph is embedded
once with `s3d-ada` (`sarkar_nd_coords(adj, dim=3, adaptive=True)`): a BFS spanning
tree from an approximate centre, children placed on a sphere code around their
parent, edge lengths `2*max(ell(parent), ell(child))` adapted to fan-out (the 3D
generalisation of Blasius et al.'s adaptive construction). Each device stores its
own coordinates and its neighbours'.

**Neurons and synapses.** Each device hosts 10 neurons. A synapse lives on the
sender as (address, weight). The address is a point in the embedding (later: a
compact path label that decodes to that point, section 7).

**Forwarding.** Strict greedy: forward to the neighbour strictly closer to the
target point; stop when none is. The stopping device delivers to the addressed
local neuron.

**Multicast without tables.** A spike leaves its source as one packet listing all
its targets. At each device the targets are grouped by next hop and the packet
splits; each branch carries only its own targets. Branches never re-merge.

**Learning.** Hebbian weights, plus periodic *rewiring*: synapses whose weight
drops below a threshold get a new address. Which address is the learning rule
(section 4).

## 2. What is known and what is not

| Ingredient | Status |
|---|---|
| Greedy routing on hyperbolic tree embeddings | Known: Kleinberg 2007; adaptive edges: Bläsius et al. 2020 |
| Greedy to an arbitrary *point* ends at the nearest node | Known: holds iff the graph contains the Delaunay graph; Sarkar 2011 proves his tree embedding is Delaunay; De Sa et al. 2018 extend it to H^n; Kleinberg 2007 uses point targets for a DHT |
| The adaptive **3D** variant used here is Delaunay | Checked here (section 3); expected from Sarkar's condition, not previously verified |
| Spikes as multicast packets across a mesh of devices | Known: SpiNNaker (with per-chip routing tables, up to 1,024 entries) |
| Rewiring toward recently-spiking senders | Known: SpiNNaker structural plasticity's "last neuron" partner selection (Bogdan et al. 2018) |
| Wireless sensor motes as neural network hardware | Proposed: Serpen 2025 (conventional addressing) |
| Neurons with learned positions in space | Spatial SNNs, Landsmeer et al. 2025 (simulation, no routing substrate) |
| Brain wiring is greedy-navigable in hyperbolic space | Allard & Serrano 2020 (motivation, not used directly) |
| **Runtime any-to-any rewiring with zero routing state on an irregular network, and its behaviour under latency, failures and header cost** | Not found in the literature - this study |

So the contribution is a systems one: putting known pieces together and measuring
what the combination buys and costs.

## 3. Setup

- **Device networks:** `mesh1k` - 2D random geometric graph, 1,000 devices, mean
  degree 9.4, diameter 33, embedding radius 27.1 (wireless-mesh-like);
  `hk1k` - Holme-Kim scale-free graph, 1,000 devices, mean degree 4.0, max degree
  114, diameter 8, radius 12.2 (internet-like). `hk32k` (32,000 devices) and
  `tree4k` (a 4,000-node random tree, depth 115) for scale and stress checks.
- **Neurons:** 10 per device, 10,000 total.
- **Learning task:** 200 cell assemblies of ~50 neurons to be discovered from
  activity alone. Each step one assembly is cued (60% of members fire) plus 0.3%
  background noise. Assemblies are either *scattered* (random neurons) or *spatial*
  (all neurons on a physically contiguous cluster of mesh devices). Fan-out K = 20,
  so a random synapse hits an assemblymate 0.5% of the time: weights alone cannot
  solve the task, only rewiring can.
- **Metric:** pattern completion AUC - cue 30% of an assembly, rank every other
  neuron by summed incoming weight from the cue; 0.5 = chance, 1.0 = perfect.
- **Hebbian rule:** both fire: w += 0.1; sender fires alone: w -= 0.025; synapses
  below 0.05 are rewired every 50 steps and reset to 0.15.

All simulators are vectorised NumPy. Strict greedy is deterministic in (device,
target), so routing all sources toward one target at once is exact; the vectorised
router is asserted equal to the repo's `greedy_strict` and the multicast counter to
a brute-force prefix trie.

## 4. Results

### 4.1 The routing substrate (7a)

| | mesh, random wiring | mesh, local wiring | hk, random | hk, local |
|---|---|---|---|---|
| Delivery (1M synapses) | 100% | 100% | 100% | 100% |
| Stretch vs shortest path | 1.32 | 1.32 | 1.11 | 1.11 |
| Hops mean / p99 | 16.2 / 30 | 4.1 / 21 | 4.6 / 7 | 4.0 / 7 |
| Transmissions per spike, unicast -> multicast (K=100) | 1,618 -> 310 | 409 -> 107 | 455 -> 167 | 401 -> 145 |
| Table entries per device, SpiNNaker-style | 2,295 | 677 | 771 | 607 |
| State per device here (floats) | 28 | 28 | 12 | 12 |

"Local wiring" draws target devices with probability ~ exp(-hops/1.5).

The cost: the spanning tree's root concentrates traffic. With all-pairs traffic the
hottest mesh device carries 26.7x the mean load, versus 7.6x under shortest-path
routing. On `hk1k` the hub is a bottleneck under any routing (144.7x vs 92.2x).

### 4.2 Point addressing is a guarantee (7b)

If every pair of devices whose Voronoi cells touch is linked, greedy toward any
point reaches the device nearest to it (triangle inequality at the point where the
geodesic leaves the current cell); if some touching pair is not linked, a point just
across their shared boundary traps greedy. For a tree embedding this reduces to: is
the embedding's Voronoi diagram dual to the spanning tree?

Test: for every device, sample points in the region where it beats all its *tree*
neighbours - radially and along each tree edge's perpendicular bisector, where a
non-tree cell would have to touch - and check that it is globally nearest.

| Graph (radius) | Embedding | In-cell points | Violations |
|---|---|---|---|
| mesh1k (27.1) | s3d-ada | 392k | **0** |
| hk1k (12.2) | s3d-ada | 417k | **0** |
| hk32k (22.6) | s3d-ada | 168k | **0** |
| tree4k (28.3, the float64 clamp) | s3d-ada | 1.12M | 420,952 |
| mesh1k | fixed edge lengths | 402k | 9,089 |
| mesh1k | s3d-ada, every node jittered 0.3 | 386k | 7,935 |

The adaptive 3D embedding is Delaunay wherever it fits the float64 radius budget
(~28). `tree4k` fails only because depth 115 runs into that clamp (every violation
has its node at radius 24-28.3); fixed edge lengths fail geometrically at hubs too
short for their fan-out, exactly Sarkar's condition.

Two methodological notes. The jittered control is essential: it fails the cell test
at 300-530 devices yet still scores 2,000/2,000 on greedy-to-random-points, so
random-point tests are too weak to establish the property. And near the rim the
expanded distance formula |y|^2 - 2y.x + |x|^2 cancels catastrophically (distances
of exactly 0); direct differences are required.

### 4.3 Learning: rewiring yes, geometry no (7c, 7d)

Rewiring rules compared (fan-out 20 for all, mesh1k, 10k steps, 3 seeds, sd <= 0.01):

| Rule | Assemblymate synapses (scattered / spatial) | Completion AUC |
|---|---|---|
| Fixed wiring | 0.5% / 0.6% | 0.52 |
| Fixed wiring, K = 200 (10x budget) | 0.5% / 0.6% | 0.62-0.63 |
| Jump to a random neuron (synaptic turnover) | 4.3% / 5.1% | 0.60 |
| Random geometric step (~1 edge) | 0.8% / 0.7% | 0.50-0.51 |
| Halfway along the geodesic toward a co-firing sender | 4.3% / 9.9% | 0.52-0.54 |
| **Copy: jump to the address of a neuron that just spiked into me while I fired** | **14.0% / 16.0%** | **0.67-0.68** |

The copy rule needs only information already in the packets (the sender's
address) and only that any address be instantly valid - which point addressing
provides. Run long, it keeps improving:

| Steps | Copy: mates | Copy: AUC | Random turnover: AUC | Fixed K=200: AUC |
|---|---|---|---|---|
| 10k | 14-16% | 0.67-0.68 | 0.61 | 0.62-0.63 |
| 50k | 45-48% | 0.88-0.92 | 0.81-0.82 | 0.62-0.63 |
| 100k | 64-67% | 0.96-0.97 | - | - |
| 150k | 76-78% | 0.97-0.99 | - | - |

(10k-50k: 2 seeds; 100k-150k: one run per assembly type.)

**Why geometric moves fail.** The embedding is tree-shaped. The geodesic between two
distant points passes near their common ancestor, so "halfway toward" lands on
near-root cells: in one probe 1% of neurons ended up receiving 68% of all synapses
and 68% received none. A random step goes mostly outward (hyperbolic volume grows
toward the boundary), i.e. into the same subtree, so it keeps re-sampling the same
few receivers. Interpolating between addresses means "go up the tree"; perturbing one
means "go down it"; neither tracks activity. **The geometry is for routing; learning
should treat addresses as opaque labels and take candidates from traffic.**

### 4.4 Latency: a locality-biased learner (7e)

Every spike routed for real: one tick per hop; cued neurons fire at a random tick in
[0, W/2); a spike counts as co-firing only if it arrives before the window W closes
(late arrivals are depressed). mesh1k, 30k steps, copy rule, one seed:

| Window W (ticks) | Scattered: AUC | Scattered: mean hops of learned synapses | Spatial: AUC |
|---|---|---|---|
| no latency | 0.853 | 16.2 | 0.808 |
| 32 | 0.806 | 15.2 | 0.828 |
| 16 | 0.641 | 9.4 | 0.836 |
| 8 | 0.557 | 5.9 | 0.855 |

Late spikes from distant assemblymates are weakened and pruned, so only short
connections survive. Spatial assemblymates sit ~1 hop apart and are unaffected
(differences across windows are within single-seed noise). **Design rule:** hold
patterns for at least ~2x the typical path latency - at ~1 ms per wireless hop,
16-hop paths need windows of 32 ms or more - or only short-range correlations are
learnable. The no-latency case reproduces the unrouted simulation (0.853 vs 0.847),
confirming that the direct-lookup shortcut used in 4.3 is equivalent to routing.

### 4.5 The root hotspot: several embeddings (7f)

Embed the same device graph k times, each from a BFS tree rooted at a different
central device (roots whose embedding would exceed the radius budget are rejected;
all kept embeddings are Delaunay). A packet carries its embedding id; each synapse
uses the embedding with the shortest path. mesh1k, all-pairs traffic:

| k | Hottest device / mean | Mean hops | Multicast transmissions per spike (K=20) | State per device (floats) |
|---|---|---|---|---|
| 1 | 26.7 | 16.2 | 129 | 28 |
| 2 | 16.2 | 14.8 | 135 | 57 |
| 3 | 12.4 | 14.5 | 150 | 85 |
| 4 | 11.8 | 14.4 | 159 | 113 |

Shortest-path routing reference: 7.6. Two embeddings is the sweet spot (hotspot
-40%, hops -9%, +5% transmissions). Paths shorten too little to change the latency
rule. Multicast gets more expensive because targets split across embeddings share
fewer branches. On the scale-free graph the hub, not the root, is the bottleneck;
more trees bring it only to the shortest-path level (98x vs 92x).

### 4.6 Self-repair without rebuilding anything (7g)

Kill devices; survivors keep their coordinates and forward greedily over live
neighbours only. Nothing is re-embedded and no state is rebuilt.

Routing alone does **not** heal - holes in the spanning tree create dead ends for
routes passing near them:

| Failure | Synapses delivered to the right device |
|---|---|
| none | 100% |
| 5% random | 61% |
| 10% random | 43% |
| 30% random | 9% |
| 10% in one physical patch | 30% |
| 5% around the tree root | 30% |

Learning heals anyway. Spatial assemblies, window 16, copy rule: train 30k steps,
kill devices, continue 20k steps:

| Failure | Right after | Keep learning | Perfect instant re-routing | No failure (control) | Frozen |
|---|---|---|---|---|---|
| 10% random | 0.823 | **0.897** | 0.895 | 0.900 | 0.823 |
| 30% random | 0.797 | **0.877** | 0.889 | 0.900 | 0.797 |
| 10% one patch | 0.832 | **0.900** | 0.901 | 0.900 | 0.832 |
| 5% at root | 0.838 | **0.903** | 0.901 | 0.900 | 0.838 |

The misdelivery falls on the synapses that don't matter: learned synapses are ~1 hop
long and rarely cross a hole (0.2-2.7% misdelivered), while 55-90% of the long,
unlearned synapses are scrambled - and those are exactly what the rule prunes
anyway. Perfect re-routing would add at most 0.012 AUC. Caveat: this holds for
locally wired networks; long synapses would not heal without re-embedding.

### 4.7 Packet size (7h, 7i)

Table-free multicast puts every target's address in the header. Cost metric:
bits x hops per spike, versus SpiNNaker-style AER (40 bits per transmission, fan-out
held in routing tables) on the same multicast tree.

**Coordinates are expensive.** A Poincaré coordinate at radius r needs ~r/ln 2 bits
to resolve; on mesh1k float32 fails (61% correct delivery) and the smallest lossless
fixed-point format is 48 bits per axis (144 bits per target, x7.4-9.8 AER).

**Path labels.** The `s3d-ada` embedding is locally reproducible: sphere codes are
seeded by fan-out, and a child's position depends only on its parent's and
grandparent's positions, the parent's child count, the child's index, and the two
fan-outs that set the edge length. So a router can rebuild exact coordinates from
the BFS path: per level, the child count and the child index, plus the target's own
child count and a 4-bit local neuron index. Child counts are Huffman-coded with one
table shared by all devices.

| Graph (tree depth) | Decoded coordinates bit-identical | Label bits | Bit-hops vs AER | Best fixed-point | First packet (K=20) |
|---|---|---|---|---|---|
| mesh1k (18) | 1000/1000 | 62 (max 106) | **x4.9** | x9.8 | 158 B |
| hk1k (5) | 1000/1000 | 34 (max 53) | **x2.5** | x5.4 | 89 B |
| hk32k (7) | 2000/2000 sampled | 58 (max 86) | - | - | - |

Delivery on decoded coordinates is 100%, so every result above carries over. Each
router needs one Möbius step per tree level to decode, plus a constant table of
sphere codes (205 floats on mesh1k, ~1,500 on hk1k), identical on every device and
independent of the wiring. Child counts are the bulk of a label (33 of 62 bits on
the mesh), and depth drives the cost: shallow trees fit a 127-byte IEEE 802.15.4
frame, the mesh's first packets still need fragmentation. The comparison is
generous to us: a table-based system would route on shortest paths (~25% fewer hops
on the mesh).

### 4.8 Case study: Dodger's object brain on a 196-device eye (7j)

A real agent instead of a synthetic task: the current-best forage brain from
[`jr-solt/dodger`](https://github.com/jr-solt/dodger) (grown patch and object types,
chained delayed value, imagined moves), mapped onto one device per patch position
(196 devices, s3d-ada, tree depth 9). Neighbour computations (object windows, shift
learning) go over greedy routes; move scores, the shared error and the shared
dictionaries go over the spanning tree. The distributed version reproduces the
original exactly when nothing fails.

| Failure at 60k of 100k steps | Score, no repair | Score, tree rebuilt |
|---|---|---|
| none (control) | 0.746 | - |
| 10% random | 0.636 | 0.705 |
| 30% random | -0.021 (blind) | 0.630 |
| centre 4x4 of the eye | 0.019 (blind) | 0.706 |
| tree root area, 5% | 0.019 (blind) | 0.743 |

Score = food caught - foe hit rate, mean of the last 20k steps, 2 seeds. Rebuilding
is free here (the brain's state is keyed by grid position), and with it the agent
loses at most 0.04 except at 30% failures. Without it, the aggregation tree is the
single point of failure: one dead ancestor removes a whole subtree from every
decision. Cost per frame: ~30 hops of latency, but ~17 Mbit - 98% of it syncing the
patch, object and shift dictionaries that every position shares. Weight sharing,
not spike traffic, is what a deployment would have to redesign.

Most of that traffic turns out to be unnecessary (7k). If devices match against a
published copy of the dictionaries and merge their accumulated matches only every
1,000 frames (count-based EMA merge, 8-bit values, lookahead also refreshed every
1,000 frames), the agent learns as well as with per-frame sync (score 0.766 vs 0.768,
2 seeds) and traffic falls ~18x, to ~1 Mbit per frame. The merge rule matters:
summing stale per-frame updates overshoots and destroys learning even at every 10
frames. The remaining ~0.3 Mbit per frame is the brain's per-frame neighbour and
tree messages.

## 5. Comparison with a table-based design

| | Table-based (SpiNNaker-style) | This design |
|---|---|---|
| Routing state per device | hundreds to thousands of multicast entries, computed offline | neighbours' coordinates (~28 floats) + a constant codebook |
| Adding / moving a synapse | update table entries along the path; offline toolchain | overwrite one address on the sender, at runtime |
| Topology | regular, purpose-built mesh | any connected graph |
| Device failure | tables must be recomputed | nothing rebuilt; learning absorbs the damage (local regime) |
| Bits per spike | one 40-bit packet per transmission | ~2.5-5x more bit-hops (path labels) |
| Path length | shortest paths | stretch 1.11 (scale-free) - 1.32 (mesh); 1.19 with two embeddings |
| Load balance | shortest-path betweenness | tree root hotspot: 26.7x mean (1 embedding), 16.2x (2) vs 7.6x |

## 6. Limitations

- **Simulation only**, at 1,000 devices (32,000 for embedding and label checks).
  Synchronous ticks, no MAC layer, collisions, packet loss, clock skew or energy
  model.
- **Synthetic task.** Cell-assembly discovery with idealised cueing; no real sensor
  data.
- **Seeds.** Learning results under latency (4.4) and failures (4.6) are single-seed
  per configuration; elsewhere seed spread was <= 0.01 AUC. Learning hyperparameters
  were tuned on short smoke runs before the main runs.
- **Long-range wiring under failure** is implied to fail by the routing results but
  not measured directly.
- **Embedding depth.** The float64 ball holds radius ~28; deeper device networks need
  the polar representation from earlier phases before point addressing holds.
- **The embedding is global.** It is computed once from the whole graph. Devices
  joining, or re-embedding after failures, were not studied.
- **Regular grids don't need any of this**: Euclidean coordinates route a grid
  without tables. The hyperbolic embedding only pays off on irregular topologies.

## 7. Open directions

- **Cheaper labels:** round fan-outs up to powers of two so child counts compress to
  1-2 bits (changes the embedding slightly), or shallower trees.
- **Load-aware embedding choice** for hub-dominated graphs.
- **Churn:** incremental embedding for joining devices; re-embedding policies that
  preserve learned addresses.
- **A real sensor dataset**, and a radio-level simulation (latency, loss, energy).

## 8. Reproducing

All scripts are in `experiments/`; results land in `results/`. Each script's
docstring describes its exact setup.

```bash
uv sync
cd experiments
uv run python phase7a_neural_overlay.py        # routing substrate, point addressing
uv run python phase7b_delaunay_check.py        # Delaunay property (~10 min)
uv run python phase7c_point_learning.py 1 2 3  # rewiring rules (one process per seed)
uv run python phase7c_point_learning.py 0      # merge seeds
uv run python phase7d_long_run.py 1            # long runs (also: 2; then 0 to merge)
uv run python phase7d_long_run.py 1 random 150000   # plateau check (also: spatial)
uv run python phase7e_routed_learning.py random     # latency (also: spatial; then merge)
uv run python phase7f_multi_embedding.py       # several embeddings
uv run python phase7g_self_repair.py routing   # failures: routing
uv run python phase7g_self_repair.py learn random 0.1   # failures: learning (see docstring)
uv run python phase7h_packet_size.py           # coordinate headers
uv run python phase7i_path_labels.py           # path labels
# Dodger case study: needs the dodger repo next to this one (see the script's docstring)
uv run python phase7j_dodger_distributed.py base 0  # then: fail 0 SCENARIO POLICY, cost 0, merge
uv run python phase7k_dodger_sync.py run 0 1000 q8 r1000   # sparse dictionary sync; cost, merge
```

## References

- R. Kleinberg. Geographic routing using hyperbolic space. INFOCOM 2007.
- R. Sarkar. Low distortion Delaunay embedding of trees in hyperbolic plane. Graph
  Drawing 2011.
- C. De Sa, A. Gu, C. Ré, F. Sala. Representation tradeoffs for hyperbolic
  embeddings. ICML 2018.
- T. Bläsius, T. Friedrich, M. Katzmann, A. Krohmer. Hyperbolic embeddings for
  near-optimal greedy routing. ACM Journal of Experimental Algorithmics 25, 2020
  (ALENEX 2018).
- P. A. Bogdan, A. G. D. Rowley, O. Rhodes, S. B. Furber. Structural plasticity on the
  SpiNNaker many-core neuromorphic system. Frontiers in Neuroscience, 2018.
- A. Allard, M. Á. Serrano. Navigable maps of structural brain networks across
  species. PLoS Computational Biology, 2020.
- G. Serpen. Wireless sensor networks as parallel and distributed hardware platform
  for artificial neural networks. arXiv:2510.26492, 2025.
- M. Ghaffari, B. Hariri, S. Shirmohammadi. On the necessary and sufficient
  condition of greedy routing supporting geographical data networks.
  arXiv:0903.5208, 2009.
- L. P. L. Landsmeer, A. Movahedin, M. Negrello, S. Hamdioui, C. Strydis. Spatial
  spiking neural networks enable efficient and robust temporal computation.
  arXiv:2512.10011, 2025.
