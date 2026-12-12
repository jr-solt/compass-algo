# Phase 8c: coarse-to-fine addressing - waypoint chains (2026-12-12)

**Question.** 8a and 8b could only use contract targets at radius ≤ 7: 29% of hk1k's
devices and 10% of mesh1k's. Is that wall in routing or in the encoder? And does it go
away if an address becomes a chain of shallow waypoints, each one expressed in the
previous waypoint's frame?

**Setup.**
- **Substrates:** 7a's hk1k and mesh1k with s3d-ada, unchanged.
- **Data and training:** 8a's mixture (64 old + 16 new leaves in R^64), MLP 64 → 128 → 128,
  6000 steps. The one change is that target devices are drawn from all devices, with
  no radius cap.
- **Seeds:** 8 (0–7). Results are mean ± 95% t-CI over seeds unless noted.
- **Reproduce:** `uv run python phase8c/run.py --seed N`, then
  `uv run python phase8c/report.py`. The full tables are in `out/tables.md`.
- **Runtime:** 297–374 s per seed for both graphs including sleep, at 1 torch thread
  with 4 seeds in parallel on a 4-core container. That is under 6.5 min per seed,
  well inside the ~15-min budget.

### Design

- **Contract.** A chain w_0 = root → w_1 → … → w_L = t along s3d-ada's own BFS tree.
  w_k is the deepest ancestor of t (or t itself) within hyperbolic distance 6 of
  w_{k-1}. The address is a_k = w_k's position in w_{k-1}'s frame, so every address
  has radius ≤ 6.
  - K = 3 (hk), 6 (mesh).
  - Chain lengths L, counted for L = 0…K: hk [1, 114, 754, 131]; mesh
    [1, 63, 224, 325, 283, 97, 7].
  - No tree edge exceeds 6, so every chain is well defined.
- **Stop token.** Chains shorter than K are padded with the origin. In its own frame,
  a device owns the origin, so padding stops the walk in place at zero hops.
- **Frames.** Device v's frame is the boost that takes v to the origin. Each device
  stores, per neighbour, the 4×4 Lorentz matrix from its frame to the neighbour's,
  and the neighbour's position in its own frame. Both are computed in mpmath (60
  digits) from the float64 embedding, then rounded to float64.
- **Routing, level by level.**
  - Leg 1: a_1 is a root-frame point of radius ≤ 6, so it is a shallow global point.
    It is routed with 7a's own global greedy, which is exact for shallow points.
  - Legs ≥ 2: the packet carries the target in the current device's frame and
    multiplies by the stored matrix on every hop. It compares cosh d = −⟨p, q⟩_L
    across neighbours (strict greedy), and when a leg stops it loads a_{k+1} in the
    new device's own frame.
  - A first version also carried leg 1 through local frames. It failed: a deep
    source sees the target 18–33 units away, and a long hub edge of length l
    amplifies rounding by about e^(l+d). Oracle reach was 96.3% on hk, with
    composition errors up to 15 hyperbolic units. Legs ≥ 2 don't have this problem,
    because greedy only ever moves closer to a target that starts ≤ 6 away, so every
    edge used is ≤ 12 long.
- **Encoder.** It outputs K points, each passed through exp_0, and is trained on the
  mean per-level hyperbolic distance.
  - Baseline: 8a's single global address, uncapped, with the same data, network and
    steps.
- **Reachability.** A target is "reachable" if at least 90% of its held-out inputs
  route to it. Each seed contributes 64 targets, for 512 in total per graph.

**First attempt, discarded.** One leaf per device (1000 leaves, wider MLP). Even
shallow targets were only about 40% accurate for both encoders. That is a limit on
memorizing a 1000-entry random lookup table, not a depth limit, so I went back to 8a's
64 leaves and sampled the targets from all depths instead.

## Step 0: where is the wall? **In the encoder, not in routing.**

There is no encoder here. 7a's global greedy routes to every device's exact float64
coordinate from 10 random sources: **100% of the 1000 devices are reached from every
source, on both graphs, at every depth**. The deepest mesh devices sit at r = 27.1;
7b's Delaunay result already implied this.

I then gave the router a coordinate that is exact except for a relative error eps on
the tangent vector at the origin, which is the encoder's output space. Reach % by
device radius:


| graph | eps (rel. error on tangent vector) | r [0, 4) | r [4, 7) | r [7, 10) | r [10, 14) |
|---|---|---|---|---|---|
| hk | 0 (exact float64) | 100 | 100 | 100 | 100 |
| hk | 1e-08 | 100 | 100 | 100 | 100 |
| hk | 1e-06 | 100 | 100 | 100 | 100 |
| hk | 0.0001 | 100 | 100 | 100 | 67 |
| hk | 0.001 | 100 | 100 | 73 | 4 |
| hk | 0.01 | 100 | 76 | 9 | 0 |
| hk | 0.1 | 100 | 38 | 0 | 0 |

devices per bin: [0, 4): 1, [4, 7): 293, [7, 10): 575, [10, 14): 131

| graph | eps (rel. error on tangent vector) | r [0, 4) | r [4, 7) | r [7, 10) | r [10, 14) | r [14, 18) | r [18, 22) | r [22, 28) |
|---|---|---|---|---|---|---|---|---|
| mesh | 0 (exact float64) | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| mesh | 1e-08 | 100 | 100 | 100 | 100 | 100 | 65 | 1 |
| mesh | 1e-06 | 100 | 100 | 100 | 100 | 45 | 0 | 0 |
| mesh | 0.0001 | 100 | 100 | 99 | 22 | 0 | 0 | 0 |
| mesh | 0.001 | 100 | 100 | 55 | 1 | 0 | 0 | 0 |
| mesh | 0.01 | 100 | 69 | 4 | 0 | 0 | 0 | 0 |
| mesh | 0.1 | 85 | 8 | 0 | 0 | 0 | 0 | 0 |

devices per bin: [0, 4): 26, [4, 7): 69, [7, 10): 152, [10, 14): 266, [14, 18): 274, [18, 22): 178, [22, 28): 35

The needed output precision falls off like e^-r:
- r 7–10 needs eps ≲ 1e-4.
- r 14–18 needs ≲ 1e-8.
- r 22–28 is not reachable even at 1e-8.

An MLP trained with Adam lands around 1e-2 to 1e-3, which matches the baseline's
cliff at r ≈ 7 below. **The wall is the encoder's output resolution.** The router never
needed more than float64 coordinates.

## Oracle chains: exact chained addresses, all 1000 devices

10 random sources per device, compared with 7a's global greedy to the exact coordinate
and with shortest paths:


| graph | K | chain lengths (0..K) | reached % | hops chain / global greedy | stretch vs shortest path (chain / global) | composition error max (p99) | Lorentz norm rel. dev. max | ties stop / choice |
|---|---|---|---|---|---|---|---|---|
| hk | 3 | [1, 114, 754, 131] | 100.00 | 4.61 / 4.55 | 1.119 / 1.104 | 2.5e-11 (7.8e-12) | 5.0e-11 | 0 / 200 |
| mesh | 6 | [1, 63, 224, 325, 283, 97, 7] | 100.00 | 17.65 / 16.19 | 1.366 / 1.254 | 2.7e-11 (7.9e-12) | 5.5e-11 | 0 / 756 |

Stretch by target tree depth:

| graph | target tree depth | routes | chain stretch | global greedy stretch |
|---|---|---|---|---|
| hk | [0, 2) | 1148 | 1.051 | 1.051 |
| hk | [2, 4) | 8107 | 1.118 | 1.103 |
| hk | [4, 6) | 728 | 1.204 | 1.17 |
| mesh | [0, 2) | 120 | 1.046 | 1.046 |
| mesh | [2, 4) | 460 | 1.109 | 1.105 |
| mesh | [4, 6) | 1078 | 1.214 | 1.167 |
| mesh | [6, 9) | 2238 | 1.32 | 1.22 |
| mesh | [9, 12) | 2669 | 1.385 | 1.267 |
| mesh | [12, 19) | 3424 | 1.439 | 1.299 |

- **Every device is reachable.** Every level hits its waypoint.
- **Composition error stays at 1e-11.** I measured the hyperbolic distance between
  the target carried through the Lorentz products and the exact position of the
  waypoint in the current frame, at every hop of legs ≥ 2. It stays ≤ 2.7e-11 over
  routes of up to 36 hops, and the Lorentz norm drifts by ≤ 5.5e-11 (relative).
  Nothing needed re-normalizing.
- **Cost: modest extra stretch.** Chains detour through shallow waypoints: hk 1.12 vs
  1.10, mesh 1.37 vs 1.25 against shortest paths. The gap grows with target depth
  (mesh depth ≥ 12: 1.44 vs 1.30).
- **Ties.** There are no stop ties. The "choice ties" (two neighbours within 1e-12
  relative) are sibling devices placed symmetrically by the sphere codes. They change
  which hop is taken, never where the walk ends.

## Encoders: global address vs waypoint chain (8 seeds × 64 targets)


| graph | encoder | test acc % | reachable % (acc ≥ 90%) | reachable % (acc ≥ 50%) | acc shallow (r ≤ 7) % | acc deep (r > 7) % | deep − shallow (pts) |
|---|---|---|---|---|---|---|---|
| hk | global address (8a, uncapped) | 62.0 ± 2.5 | 57.0 ± 2.2 | 63.1 ± 3.0 | 98.8 ± 0.8 | 45.0 ± 2.9 | -53.8 ± 2.8 |
| hk | waypoint chain | 99.9 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.9 ± 0.1 | -0.1 ± 0.1 |
| mesh | global address (8a, uncapped) | 14.2 ± 3.7 | 13.9 ± 3.8 | 14.5 ± 3.6 | 88.6 ± 11.9 | 7.0 ± 4.1 | -81.5 ± 14.3 |
| mesh | waypoint chain | 96.2 ± 2.7 | 96.3 ± 3.2 | 96.9 ± 2.6 | 92.2 ± 9.0 | 96.7 ± 2.2 | 4.5 ± 7.4 |

seeds: [0, 1, 2, 3, 4, 5, 6, 7]

![reachability vs depth](reach_vs_depth.png)

*Fraction of targets reachable (≥ 90% of held-out inputs delivered), by target radius,
with targets pooled over 8 seeds. Dashed: exact coordinates with no encoder (Step 0).*

The global address collapses beyond r ≈ 7, as in 8a: it reaches 0% of hk targets at
r 10–14 and 0% of mesh targets beyond r 10. The chain is flat with depth.
- **hk:** 99.9% accuracy, every target reachable in every seed.
- **mesh:** 96.2 ± 2.7%, with 96.3 ± 3.2% reachable.

The mesh shortfall is **not depth**. Mesh's deep targets are more accurate than its
shallow ones, 96.7% vs 92.2%:
- **Where the errors are:** almost all of them are level-1 misses, 3.6% of inputs.
- **Who misses:** about 2 whole leaves per seed (19 of 512 targets) whose root-frame
  address the encoder never learned, while every other target is near-perfect.
- **Not the cells:** these targets' cell margins are no smaller than the rest
  (all ≥ 1.1).
- **It is undertraining:** with 3× the training steps (18k, mesh, seeds 0–3,
  `out/diag_18k_steps/`), the chain encoder reaches **99.9% accuracy and 100%
  reachability in all 4 seeds**, with 0 level-1 misses. The baseline only moves from
  13–22% to 14–28%.

## Per-level error and how it propagates

"Encoder error, true frame" = a_k lands outside w_k's cell in the correct frame
w_{k-1}, judged independently of the levels before it. "Stop" rows are padded levels,
where the target is the origin.


| graph | level | kind | inputs/seed | encoder error, true frame % | error given previous levels right % | wrong at this level (any cause) % |
|---|---|---|---|---|---|---|
| hk | 1 | waypoint | 6387 | 0.01 ± 0.01 | 0.01 ± 0.01 | 0.01 ± 0.01 |
| hk | 1 | stop | 100 | 0.00 | 0.00 | 0.00 |
| hk | 2 | waypoint | 5650 | 0.10 ± 0.04 | 0.10 ± 0.04 | 0.11 ± 0.04 |
| hk | 2 | stop | 750 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| hk | 3 | waypoint | 837 | 0.01 ± 0.02 | 0.01 ± 0.02 | 0.08 ± 0.08 |
| hk | 3 | stop | 5562 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.10 ± 0.04 |
| mesh | 1 | waypoint | 6362 | 3.55 ± 2.70 | 3.55 ± 2.70 | 3.55 ± 2.70 |
| mesh | 1 | stop | 100 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| mesh | 2 | waypoint | 5912 | 0.21 ± 0.08 | 0.17 ± 0.07 | 3.11 ± 2.14 |
| mesh | 2 | stop | 487 | 0.04 ± 0.10 | 0.00 ± 0.00 | 10.84 ± 14.90 |
| mesh | 3 | waypoint | 4675 | 0.12 ± 0.05 | 0.10 ± 0.05 | 2.00 ± 1.74 |
| mesh | 3 | stop | 1725 | 0.00 ± 0.00 | 0.00 ± 0.00 | 8.71 ± 6.98 |
| mesh | 4 | waypoint | 2650 | 0.05 ± 0.04 | 0.04 ± 0.03 | 0.74 ± 0.91 |
| mesh | 4 | stop | 3750 | 0.00 ± 0.00 | 0.00 ± 0.00 | 5.94 ± 4.63 |
| mesh | 5 | waypoint | 725 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.26 ± 0.15 |
| mesh | 5 | stop | 5675 | 0.00 ± 0.00 | 0.00 ± 0.00 | 4.19 ± 2.96 |
| mesh | 6 | waypoint | 100 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| mesh | 6 | stop | 6375 | 0.00 ± 0.00 | 0.00 ± 0.00 | 3.79 ± 2.70 |

Propagation: once a level goes wrong, how often the packet still ends at the target:

| graph | first wrong level | inputs/seed | still delivered to t % |
|---|---|---|---|
| hk | 1 | 2 | 0.0 ± 0.0 |
| hk | 2 | 6 | 0.0 ± 0.0 |
| hk | 3 | 1 | 0.0 |
| mesh | 1 | 226 | 0.0 ± 0.0 |
| mesh | 2 | 10 | 0.0 ± 0.0 |
| mesh | 3 | 5 | 0.0 ± 0.0 |
| mesh | 4 | 2 | 0.0 ± 0.0 |

- **Per-level encoder error is small and doesn't grow with level.**
  - hk: ≤ 0.1% at every level.
  - mesh: 3.6% at level 1 (the undertrained leaves above), then 0.2%, 0.1%, 0.05%,
    0% at levels 2–5.
  - Stop tokens: ≤ 0.04%.
- **Errors never recover.** Once a level is wrong, 0 of the 2,000+ inputs affected
  still reached t. The next address is then read in the wrong device's frame, which
  points somewhere else entirely. So the end-to-end error is the sum of the first
  errors. The rows "wrong at this level (any cause)" on mesh stop levels (4–11%)
  are those inherited level-1 errors, not new ones.
- **Implication.** Level 1 must be the most reliable, both in training and in
  consolidation, and the sleep results below agree.

## Sleep with chained addresses

Same protocol as 8a/8b (shift 1.0, 16 new leaves, 3000 steps, lr 1e-2, λ = 0.3,
replay 20 per old leaf). The anchor is 8b's best, C+noise (σ = 1 × leaf std,
m = 0.1). It is applied per level, in the true frame w_{k-1}, against the pre-sleep
owner, and competitors are the 64 devices nearest the pre-sleep address.

The level weights (mean 1) are:
- uniform;
- shallow, ∝ K…1;
- deep, ∝ 1…K.


| graph | shift | condition | seeds | e2e held-out flip % | e2e replay flip % | new-task acc % | old held-out acc % | hinge active % | sec |
|---|---|---|---|---|---|---|---|---|---|
| hk | 1.0 | A | 8 | 24.28 ± 3.54 | 24.11 ± 3.75 | 99.9 ± 0.1 | 75.7 ± 3.6 | 0.0 ± 0.0 | 9 |
| hk | 1.0 | C+noise uniform | 8 | 0.74 ± 0.34 | 0.16 ± 0.29 | 100.0 ± 0.1 | 99.3 ± 0.3 | 4.8 ± 0.7 | 28 |
| hk | 1.0 | C+noise shallow | 8 | 0.68 ± 0.18 | 0.08 ± 0.14 | 99.1 ± 1.8 | 99.4 ± 0.2 | 4.7 ± 0.7 | 28 |
| hk | 1.0 | C+noise deep | 8 | 0.84 ± 0.31 | 0.12 ± 0.16 | 100.0 ± 0.0 | 99.2 ± 0.3 | 5.0 ± 0.7 | 28 |
| mesh | 1.0 | A | 8 | 57.97 ± 3.59 | 58.64 ± 3.29 | 98.2 ± 2.4 | 41.3 ± 3.5 | 0.0 ± 0.0 | 10 |
| mesh | 1.0 | C+noise uniform | 8 | 2.55 ± 0.40 | 0.84 ± 0.20 | 94.8 ± 5.3 | 95.2 ± 2.4 | 10.4 ± 0.7 | 42 |
| mesh | 1.0 | C+noise shallow | 8 | 2.21 ± 0.44 | 0.65 ± 0.17 | 94.7 ± 6.0 | 95.6 ± 2.5 | 9.7 ± 0.7 | 42 |
| mesh | 1.0 | C+noise deep | 8 | 5.23 ± 1.05 | 2.58 ± 0.47 | 94.9 ± 5.4 | 93.5 ± 2.0 | 11.9 ± 0.8 | 41 |

Per level (waypoint levels; flip = owner of a_k in the true frame w_{k-1} changed):

| graph | condition | level | held-out flip % | replay flip % | held-out drift |
|---|---|---|---|---|---|
| hk | A | 1 | 8.78 ± 1.33 | 8.83 ± 1.59 | 1.670 ± 0.096 |
| hk | A | 2 | 21.37 ± 4.70 | 20.93 ± 4.91 | 1.138 ± 0.145 |
| hk | A | 3 | 7.26 ± 4.92 | 7.39 ± 5.18 | 0.362 ± 0.138 |
| hk | C+noise uniform | 1 | 0.48 ± 0.33 | 0.13 ± 0.30 | 0.735 ± 0.104 |
| hk | C+noise uniform | 2 | 0.34 ± 0.13 | 0.03 ± 0.04 | 0.454 ± 0.050 |
| hk | C+noise uniform | 3 | 0.03 ± 0.05 | 0.00 ± 0.00 | 0.177 ± 0.064 |
| hk | C+noise shallow | 1 | 0.29 ± 0.15 | 0.05 ± 0.12 | 0.693 ± 0.047 |
| hk | C+noise shallow | 2 | 0.46 ± 0.18 | 0.03 ± 0.04 | 0.456 ± 0.044 |
| hk | C+noise shallow | 3 | 0.09 ± 0.09 | 0.00 ± 0.00 | 0.173 ± 0.059 |
| hk | C+noise deep | 1 | 0.58 ± 0.30 | 0.10 ± 0.16 | 0.810 ± 0.054 |
| hk | C+noise deep | 2 | 0.38 ± 0.11 | 0.02 ± 0.05 | 0.477 ± 0.042 |
| hk | C+noise deep | 3 | 0.02 ± 0.05 | 0.00 ± 0.00 | 0.166 ± 0.062 |
| mesh | A | 1 | 39.13 ± 4.12 | 39.26 ± 3.99 | 1.662 ± 0.147 |
| mesh | A | 2 | 41.57 ± 5.57 | 42.54 ± 5.53 | 1.820 ± 0.202 |
| mesh | A | 3 | 39.21 ± 3.81 | 38.68 ± 3.82 | 1.586 ± 0.110 |
| mesh | A | 4 | 24.74 ± 2.77 | 24.40 ± 2.72 | 1.010 ± 0.089 |
| mesh | A | 5 | 9.07 ± 7.53 | 8.31 ± 6.80 | 0.370 ± 0.128 |
| mesh | A | 6 | 3.50 ± 44.47 | 2.50 ± 31.77 | 0.349 ± 1.108 |
| mesh | C+noise uniform | 1 | 1.57 ± 0.43 | 0.48 ± 0.28 | 0.513 ± 0.066 |
| mesh | C+noise uniform | 2 | 0.88 ± 0.29 | 0.28 ± 0.16 | 0.455 ± 0.047 |
| mesh | C+noise uniform | 3 | 0.65 ± 0.20 | 0.15 ± 0.10 | 0.401 ± 0.030 |
| mesh | C+noise uniform | 4 | 0.35 ± 0.14 | 0.08 ± 0.09 | 0.270 ± 0.036 |
| mesh | C+noise uniform | 5 | 0.06 ± 0.08 | 0.00 ± 0.00 | 0.097 ± 0.033 |
| mesh | C+noise uniform | 6 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.010 ± 0.007 |
| mesh | C+noise shallow | 1 | 1.26 ± 0.49 | 0.35 ± 0.21 | 0.520 ± 0.069 |
| mesh | C+noise shallow | 2 | 0.63 ± 0.19 | 0.18 ± 0.12 | 0.452 ± 0.047 |
| mesh | C+noise shallow | 3 | 0.70 ± 0.11 | 0.12 ± 0.10 | 0.403 ± 0.047 |
| mesh | C+noise shallow | 4 | 0.36 ± 0.15 | 0.12 ± 0.09 | 0.285 ± 0.013 |
| mesh | C+noise shallow | 5 | 0.04 ± 0.08 | 0.00 ± 0.00 | 0.113 ± 0.062 |
| mesh | C+noise shallow | 6 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.010 ± 0.003 |
| mesh | C+noise deep | 1 | 4.06 ± 0.96 | 2.22 ± 0.56 | 0.561 ± 0.046 |
| mesh | C+noise deep | 2 | 1.52 ± 0.48 | 0.41 ± 0.19 | 0.467 ± 0.045 |
| mesh | C+noise deep | 3 | 0.66 ± 0.18 | 0.09 ± 0.10 | 0.401 ± 0.042 |
| mesh | C+noise deep | 4 | 0.42 ± 0.12 | 0.14 ± 0.10 | 0.265 ± 0.038 |
| mesh | C+noise deep | 5 | 0.01 ± 0.03 | 0.00 ± 0.00 | 0.085 ± 0.028 |
| mesh | C+noise deep | 6 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.009 ± 0.036 |

Stop-token levels:

| graph | condition | set | stop-token flip % (all padded levels) |
|---|---|---|---|
| hk | A | replay | 1.44 ± 1.43 |
| hk | A | heldout | 1.35 ± 1.32 |
| hk | C+noise uniform | replay | 0.00 ± 0.00 |
| hk | C+noise uniform | heldout | 0.04 ± 0.08 |
| hk | C+noise shallow | replay | 0.00 ± 0.00 |
| hk | C+noise shallow | heldout | 0.01 ± 0.01 |
| hk | C+noise deep | replay | 0.00 ± 0.00 |
| hk | C+noise deep | heldout | 0.02 ± 0.04 |
| mesh | A | replay | 3.47 ± 3.13 |
| mesh | A | heldout | 4.08 ± 3.66 |
| mesh | C+noise uniform | replay | 0.01 ± 0.03 |
| mesh | C+noise uniform | heldout | 0.06 ± 0.06 |
| mesh | C+noise shallow | replay | 0.00 ± 0.00 |
| mesh | C+noise shallow | heldout | 0.05 ± 0.05 |
| mesh | C+noise deep | replay | 0.12 ± 0.23 |
| mesh | C+noise deep | heldout | 0.10 ± 0.14 |


**Reading the sleep results.**
- **No anchor (A):** chained addresses drift just as in 8a. Held-out end-to-end flips
  are 24% (hk) and 58% (mesh), and the levels with enough inputs flip 7–42%.
- **Per-level C+noise:** end-to-end held-out flips fall to 0.7–0.8% (hk) and
  2.2–2.6% (mesh), and replay flips to 0.1–0.2% (hk) and 0.65–0.84% (mesh). These ranges are for the
  uniform and shallow weights; mesh with deep weights does worse (held-out 5.2%,
  replay 2.6%).
- **Per-level held-out flips:**
  - hk: < 1% at every level (max 0.58%).
  - mesh: < 1% at levels 2–6. **Level 1 is 1.26–1.57%** under uniform or shallow
    weighting.
  - Because errors don't recover, the end-to-end rate is roughly the sum over levels
    (mesh uniform: 1.57 + 0.88 + 0.65 + 0.35 + 0.06 ≈ 3.5% upper bound, 2.55%
    observed).
- **Stop tokens hold:** ≤ 0.12% flips under any anchor, against 1.4–4% with none.
- **Level weighting matters, and shallow-heavy is best.**
  - Shallow weighting gives the lowest level-1 and end-to-end flips on mesh
    (1.26% and 2.21%, against uniform's 1.57% and 2.55%).
  - Deep weighting is clearly worst (level 1: 4.06%, end-to-end 5.23%). It starves
    the level everything else depends on.
  - On hk, all three are within noise.
- **New-task cost:**
  - hk: 0 (99–100% under every condition).
  - mesh: −3.4 points against A (94.8 ± 5.3 vs 98.2 ± 2.4, about half a cluster).
    This is the same per-anchor cost 8b measured with flat addresses.

## Verdict against the success criteria

| criterion | hk1k | mesh1k |
|---|---|---|
| Step 0: deep targets reachable with exact coordinates? | **yes, 100%**: the wall is the encoder | **yes, 100%** |
| > 80% of devices reachable (baseline ~10% / 57%) | **yes: 100.0%** (global address 57.0 ± 2.2%) | **yes: 96.3 ± 3.2%** (global 13.9 ± 3.8%); 100% with 3× training |
| deep accuracy within 5 points of shallow | **yes: −0.1 ± 0.1** | **yes: +4.5 ± 7.4** (deep is *better*; shallow suffers from the level-1 undertraining) |
| per-level flips < 1% | **yes**: held-out ≤ 0.58%, replay ≤ 0.13% at every level | **partly** (uniform or shallow weights): replay < 1% at every level; held-out < 1% at levels 2–6 but **1.26% (shallow weights) to 1.57% (uniform) at level 1** |

## What this means

1. **The depth wall was never in routing.** With exact float64 coordinates, greedy
   reaches every device on both graphs. 8a and 8b's r ≤ 7 limit is a property of
   *emitting* a deep Poincaré point, which needs ~e^-r output precision. The
   eps-perturbation table puts numbers on it: r 7–10 needs 1e-4, r 14–18 needs 1e-8.
2. **Chaining removes the wall at no precision cost.** Each address is a point of
   radius ≤ 6 in its own waypoint's frame, the regime where an MLP is already
   accurate (8a: 97–100%).
   - Reachable targets rise from 57% to 100% (hk) and from 14% to 96% (mesh; 100%
     with 3× training).
   - Accuracy no longer depends on depth: mesh targets at r 22–28 are 100% reachable
     with chains, 0% with a global address.
3. **Local frames are numerically clean when legs are short.** Carrying a target
   through float64 Lorentz products over 36 hops costs about 1e-11. The one place it
   breaks is a long first leg from a deep source through long hub edges, and that leg
   doesn't need frames at all, because a_1 is a shallow global point. This mirrors
   6i's mechanism: ascent and shallow targets are precision-robust, descent toward a
   deep point is not, and the chain turns one deep descent into several short,
   shallow ones.
4. **The price is stretch and serial dependence.**
   - Routes detour via shallow waypoints: mesh stretch 1.37 vs 1.25 for global
     greedy.
   - A wrong level is never recovered, so errors add up across levels, and level 1
     carries every target.
   - Both point the same way: train and anchor the shallow levels hardest. In sleep,
     shallow-heavy weights beat uniform, and deep-heavy weights are clearly worse.
5. **Consolidation carries over per level.** 8b's C+noise anchor, applied in each
   waypoint's frame, keeps every level below 1% replay flips, and every level but
   mesh's first below 1% held-out flips. Mesh level 1 sits at 1.3–1.6%, close to
   8b's flat-address held-out rate (0.7–1.5%), but the chain has K levels in series.
   So mesh's end-to-end held-out flips (2.2–2.6%) are a little above 8b's B anchor
   on flat addresses (1.3–2.1%), even though every input is now reachable. The next
   lever is the level-1 weight (shallow weighting already helps), or a larger
   step_radius so chains are shorter.
6. **Caveats.**
   - Targets are 64 random devices per seed, not all 1000 at once. The 1000-leaf
     version hit a memorization-capacity limit first, for both encoders alike.
   - Waypoints follow the embedding's BFS tree. The alternative mentioned in the
     brief, waypoints along a greedy path, was not tried.
   - Sleep was run at shift 1.0 only.
   - The level-1 miss rate depends on the training budget (the 18k-step diagnostic
     was run without sleep).
   - Numerics stayed clean throughout (float64): 0 NaN losses or outputs, all
     addresses at radius ≤ 6.11, 0 stop ties. Real routing agreed 100% with the
     local-owner composition on 5,000 sampled inputs per graph and seed.

## Numerics and routing check


| graph | seed | nan_steps | nan_outputs | addr_radius_max | route_check_n | route_check_stop_eq_owner_chain | route_check_levels_eq | route_check_stop_ties | route_check_choice_ties | seconds |
|---|---|---|---|---|---|---|---|---|---|---|
| hk | 0 | 0 | 0 | 6.0 | 5000 | 1.0 | 1.0 | 0 | 0 | 144 |
| mesh | 0 | 0 | 0 | 6.05 | 5000 | 1.0 | 1.0 | 0 | 0 | 197 |
| hk | 1 | 0 | 0 | 5.93 | 5000 | 1.0 | 1.0 | 0 | 0 | 154 |
| mesh | 1 | 0 | 0 | 6.11 | 5000 | 1.0 | 1.0 | 0 | 0 | 220 |
| hk | 2 | 0 | 0 | 5.94 | 5000 | 1.0 | 1.0 | 0 | 0 | 149 |
| mesh | 2 | 0 | 0 | 5.97 | 5000 | 1.0 | 1.0 | 0 | 0 | 203 |
| hk | 3 | 0 | 0 | 5.98 | 5000 | 1.0 | 1.0 | 0 | 0 | 147 |
| mesh | 3 | 0 | 0 | 6.11 | 5000 | 1.0 | 1.0 | 0 | 0 | 194 |
| hk | 4 | 0 | 0 | 5.91 | 5000 | 1.0 | 1.0 | 0 | 0 | 150 |
| mesh | 4 | 0 | 0 | 6.01 | 5000 | 1.0 | 1.0 | 0 | 0 | 194 |
| hk | 5 | 0 | 0 | 5.96 | 5000 | 1.0 | 1.0 | 0 | 0 | 125 |
| mesh | 5 | 0 | 0 | 6.04 | 5000 | 1.0 | 1.0 | 0 | 0 | 172 |
| hk | 6 | 0 | 0 | 5.97 | 5000 | 1.0 | 1.0 | 0 | 0 | 135 |
| mesh | 6 | 0 | 0 | 5.98 | 5000 | 1.0 | 1.0 | 0 | 0 | 194 |
| hk | 7 | 0 | 0 | 5.95 | 5000 | 1.0 | 1.0 | 0 | 0 | 148 |
| mesh | 7 | 0 | 0 | 6.05 | 5000 | 1.0 | 1.0 | 0 | 0 | 187 |
