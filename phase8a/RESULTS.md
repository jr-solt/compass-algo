# Phase 8a: routing-stable consolidation (2026-12-12)

**Hypothesis.** Parts of a neural overlay talk by sending addresses (points in H^3),
and each device owns the region of points where greedy routing stops at it. If a part
is retrained ("sleep"), drift that stays inside a region does no harm; only drift
across a region boundary breaks things. An anchor on replayed inputs should keep old
inputs routing to the same devices.

**Setup.** Both 7a substrates (`hk` = Holme-Kim 1k, max radius 12.2; `mesh` = 2D
random geometric 1k, max radius 27.1), embedded with s3d-ada (3D Poincaré ball) and
routed with 7a's strict-greedy rule. Nothing in 7a was changed: `phase8a/run.py`
imports `Net`, the graph builders and 7b's bisector sampler. Its batched router is
asserted equal to `Net.next_hop` on 200 points per graph. The part f is an MLP
64 → 128 → 128 → 3 (tanh), float64, written in torch. Its output v is mapped into the
ball by exp_0 (y = tanh|v| v/|v|), and it is trained with Adam on the hyperbolic
distance to the target. Results are over 3 seeds (0, 1, 2). Runtime is 440 s per seed
for both graphs on a 4-core CPU.
Reproduce with `uv run python phase8a/run.py --seed N`, then `uv run python phase8a/report.py`.
The full tables are in `out/summary_tables.md`.

Choices made along the way (they matter for interpreting the results):

- **Targets capped at radius ≤ 7.** For an MLP to output an address in a cell at
  radius r, it must resolve angles of about e^-r (the bits-vs-depth effect from 7h).
  In a pilot with uncapped targets, hk test routing accuracy was 57–84% (4k–12k
  steps). With the cap it was 97–100%. Natural-gradient output preconditioning made
  things worse (11–13%). So the contract uses the 294 (hk) or 95 (mesh) devices with
  r ≤ 7. Deep cells as contract targets remain unsolved.
- **λ = 0.3** (anchor weight). In the hk pilot (seed 0), λ = 1 kept flips equally
  low but cost B 24 points and C 12 points of new-task accuracy. λ = 0.3 cost about
  0. This was picked on a pilot, not on the reported seeds.
- **"New data"** means the shifted task: 16 new leaves plus the 64 old leaves at
  their shifted means, each with its contract target. The old means move by
  `shift` × D, where D ~ N(0, I) is fixed per seed. At shift 0.5, A flips only
  4.6–7%: too mild, as anticipated. The shift was raised to 0.75 and 1.0, and all
  three are reported.

## Step 0: are regions well defined? **GO**

| graph | random points (3 seeds × 10k) | same stop from all 5 starts | stop = Voronoi owner | ties |
|---|---|---|---|---|
| hk1k | 30,000 | **100%** (0 inconsistent) | 100% | 0 |
| mesh1k | 30,000 | **100%** (0 inconsistent) | 100% | 0 |

Each seed draws half its points "anchored" (a device moved a log-uniform distance of
0.01–10 in a random direction) and half "radial" (uniform direction, radius
U[0, max + 2]). The closest random point to a boundary had margin
d(2nd) − d(nearest) = 9e-6. Inconsistency vs. distance from the boundary, from a
**stress sample** placed on tree-edge bisectors (7b's sampler; 3 × 10k points):

| margin bin | hk: points / inconsistent | mesh: points / inconsistent |
|---|---|---|
| < 1e-9 (on the boundary, within float64) | 27,057 / **2** | 7,622 / **7** |
| 1e-9 to 1e-6 | 2,943 / 0 | 6,526 / 0 |
| 1e-6 to 1e-3 | – | 7,681 / 0 |
| ≥ 1e-3 | – | 7,553 / 0 |

Start-dependence exists only at exact float64 ties on a boundary. Those cases
account for every logged stop tie: 25–30 exact ties and up to ~2k relative ties
within 1e-12 per seed. As in 7b, s3d-ada regions are its Voronoi cells.
Numerics: 195–1,500 points per sample lie within 1e-10 of the ball's edge on the
mesh, and still route consistently. The 7b bisector sampler returns NaN for
260–307 mesh points (tree edges whose ends coincide at the 1 − 1e-12 clamp). These
are dropped and counted (`nan_points_dropped`).

## Step 1: contract and encoder

| graph | test routing accuracy | address error, median / p90 (hyperbolic) | median margin of test addresses |
|---|---|---|---|
| hk1k | 99.53 / 99.16 / 99.31 % | 0.15–0.18 / 0.46–0.52 | 1.04–1.05 |
| mesh1k | 98.42 / 99.88 / 99.86 % | 0.07–0.08 / 0.22–0.23 | 1.08–1.26 |

The data is a depth-3 hierarchical Gaussian mixture in R^64 with branching 4, giving
64 leaves (level std 4/2/1, noise 0.5), and 200 train / 100 test samples per leaf.
There were no NaNs, no ties, and no outputs near the edge of the ball (max output
radius 7.0).

## Step 2: sleep (main results, shifts where A > 10%)

Mean over 3 seeds. Δnew is new-task accuracy minus A's, paired by seed. One new
cluster is 6.25 points.

| graph | shift | condition | **route-flip, replayed %** | flip, held-out old % | drift mean | new-task acc % | Δnew vs A | constrained per step % |
|---|---|---|---|---|---|---|---|---|
| hk | 0.75 | A | **22.97** | 22.28 | 1.44 | 98.5 | – | 0 |
| hk | 0.75 | B | **0.23** | 1.78 | 0.21 | 95.5 | −3.1 | 100 |
| hk | 0.75 | C m=0.1 | **0.23** | 3.39 | 0.84 | 95.6 | −3.0 | 33 |
| hk | 0.75 | C m=0.5 | **0.21** | 2.30 | 0.77 | 98.9 | +0.3 | 41 |
| hk | 0.75 | C m=1 | **0.16** | 1.94 | 0.76 | 93.5 | −5.0 | 64 |
| hk | 1.0 | A | **47.50** | 46.58 | 2.72 | 95.4 | – | 0 |
| hk | 1.0 | B | **0.36** | 2.48 | 0.21 | 94.5 | −0.9 | 100 |
| hk | 1.0 | C m=0.1 | **0.31** | 5.80 | 1.30 | 94.8 | −0.7 | 32 |
| hk | 1.0 | C m=0.5 | **0.10** | 3.36 | 1.11 | 91.7 | −3.7 | 40 |
| hk | 1.0 | C m=1 | **0.10** | 2.51 | 1.00 | 90.7 | −4.7 | 64 |
| mesh | 0.75 | A | **19.38** | 18.69 | 0.87 | 91.6 | – | 0 |
| mesh | 0.75 | B | **0.52** | 1.21 | 0.12 | 89.2 | −2.3 | 100 |
| mesh | 0.75 | C m=0.1 | **0.70** | 2.74 | 0.49 | 91.2 | −0.4 | 27 |
| mesh | 0.75 | C m=0.5 | **0.57** | 1.90 | 0.39 | 91.4 | −0.2 | 36 |
| mesh | 0.75 | C m=1 | **0.00** | 0.84 | 0.26 | 85.2 | −6.4 | 59 |
| mesh | 1.0 | A | **44.37** | 44.81 | 1.87 | 91.6 | – | 0 |
| mesh | 1.0 | B | **0.31** | 1.31 | 0.12 | 88.1 | −3.5 | 100 |
| mesh | 1.0 | C m=0.1 | **0.05** | 3.88 | 0.71 | 91.5 | −0.1 | 27 |
| mesh | 1.0 | C m=0.5 | **0.21** | 2.54 | 0.57 | 89.4 | −2.2 | 37 |
| mesh | 1.0 | C m=1 | **0.00** | 1.04 | 0.34 | 88.7 | −2.9 | 59 |

(Δnew sd across seeds is 0.3–10 points. Shift 0.5, the "too mild" case, is
in `out/summary_tables.md`: A 7.0% / 4.6% flips; B and C 0.1–0.6%.) Shifted old
clusters keep 99–100% contract accuracy in every condition. Constraint counts: B
applies its anchor to 100% of replay samples on every step. In C the hinge fires on
27–43% of them per step at m ≤ 0.5, but 96–99% of buffer samples fire at least once
during sleep.

Numerics, all sleep evaluations (float64): 0 NaN losses, 0 NaN outputs, 0 points near
the edge of the ball, 0 routing ties, 0 greedy stops off the Voronoi owner.

![flip rate vs pre-sleep margin](flip_vs_margin.png)

*Flip rate of replayed old inputs by pre-sleep margin (seeds pooled; n under each
bin). Each panel shows C at the margin with the lowest flip rate.*

## Verdict against the success criteria

| criterion | result |
|---|---|
| A > 10% flips | yes at shift 0.75 (19–23%) and 1.0 (44–48%); no at 0.5 (5–7%, too mild) |
| B or C < 1% flips | **yes, every cell**: B 0.23–0.52%, C 0.0–0.70% |
| new-task acc within 3 points of A | **C m=0.1: yes in all 4 cells** (−3.0, −0.7, −0.4, −0.1; the hk 0.75 cell is right at the limit). **B: 2 of 4** (−3.1 and −3.5 miss narrowly). C m=0.5: 3 of 4. C m=1: 1 of 4. Underpowered: with 16 new clusters and 3 seeds, the sd is up to 10 points (a single cluster lost or kept). |
| C reaches B's flip rate with fewer constrained samples | **per step, yes** (27–43% vs 100% at m ≤ 0.5, same flip rate); **per sample, no**: 96–99% of the buffer is constrained at some point, so C doesn't shrink what must be stored |

## What this means

1. **Regions are real.** Greedy stops on s3d-ada do not depend on the start device,
   except for exact float64 ties on a boundary (9 of ~35k on-boundary points). That
   makes "address = point, owner = Voronoi cell" a sound interface between parts.
2. **Flips cluster at boundaries.** At the mild shift, A flips 92% of hk inputs whose
   pre-sleep margin is < 0.1 (n = 13), 10% at 0.5–1, and 0% above 4 (n = 501). Larger shifts spread
   flips to all margins. The few flips left under B and C are almost all inputs that
   were already within 0.25 of a boundary before sleep.
3. **Region tolerance buys drift room for free.** At the same replay flip rate,
   C lets old addresses move 2–6× further than B (hk, shift 1.0: 1.0–1.3 vs 0.21).
   That is the hypothesis's core claim, and it holds: drift inside a cell did not
   break routing.
4. **But the extra room is not free for inputs that weren't replayed.** Held-out old
   inputs, which are not in the buffer, flip 1–6% under anchoring. The looser the
   anchor, the more they flip: C m=0.1 flips 3.9–5.8% at shift 1.0, against
   B 1.3–2.5%. A distance anchor pins the function near the replay points, and so
   protects their neighbours too. A region hinge only guards the replayed points.
   With m = 1, C matches B on held-out inputs while keeping 2–5× more drift, but
   it pays for this in new-task accuracy (−3 to −6 points).
5. **Plasticity cost is small with a tight hinge, larger with anything stiffer.** At
   λ = 0.3, C m=0.1 costs ≤ 3 points (0–0.5 of the 16 new clusters). B and wider
   hinges cost up to ~1 cluster on average. λ = 1 cost 2–4 clusters in the pilot.
   So the best trade in this run is C m=0.1: < 1% flips with the least plasticity
   lost, at the price of the weakest protection for held-out inputs (point 4). The
   sd is up to 10 points, so these orderings are suggestive, not settled.
6. **Open limit: deep cells.** An MLP can't emit addresses for devices beyond
   r ≈ 7–8 without a better output parametrization (needed precision ~e^-r). On the
   mesh, that excludes 90% of devices (71% on hk). This is the same depth wall as 6i/7h, now on
   the encoder side.
