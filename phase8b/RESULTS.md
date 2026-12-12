# Phase 8b: closing the protection gap (2026-12-12)

**Question.** 8a's region hinge C protects the replayed inputs (< 1% flips) and leaves
old addresses 2–6× more room to drift than the distance anchor B. But old inputs that
were *not* replayed (held out) flip up to 5.8% under C, against ≤ 2.5% under B. Can
C close that gap while keeping at least half its drift freedom, without costing more
than 3 points of new-task accuracy against A?

**Setup.** This is 8a's pipeline unchanged: hk1k and mesh1k, s3d-ada, an MLP into H^3,
targets at r ≤ 7, sleep for 3000 steps at lr 1e-2, a replay buffer of 20 per old leaf,
and anchor weight 0.3. `phase8b/run.py` imports 8a's module and replays its pre-sleep
pipeline call for call, so seeds 0–2 start sleep from 8a's exact pre-sleep models
(checked: seed 0 hk test acc 0.9953 in both). Sleep uses new per-shift RNG streams,
so 8b's A/B/C rows are fresh draws, not copies of 8a's. Results use **8 seeds
(0–7)** × 2 graphs × 2 shifts (0.75, 1.0; the cells where A > 10%). Values are
mean ± 95% t-CI half-width over seeds (df = 7). Every Δ is paired by seed.

Conditions (hinge margin m = 0.1 unless named; all anchor terms at weight 0.3):

| name | loss on the replay buffer |
|---|---|
| A | none |
| B | 0.3 · d(f(x_r), y_pre) |
| C, C m=0.5, C m=1 | 0.3 · relu(d(owner) − d(nearest competitor) + m) |
| C+noise s=σ | C's hinge on the buffer **plus** one jittered copy x_r + ε per sample, ε ~ N(0, (σ·0.5)²) (0.5 = within-leaf std) |
| C+B l=λ | C + λ · B's distance term |
| C+noise+B s=σ l=λ | both (stage 2) |

Metrics: **held-out flip %** (main metric; old test inputs whose greedy stop changed),
replay flip %, drift (mean hyperbolic distance moved by replayed addresses), drift
freedom (drift ÷ C's drift in the same seed and cell), and new-task accuracy (Δ vs A,
in points).

Success, per cell: held-out flips ≤ B's mean, drift freedom ≥ 0.5, and new-task
accuracy within 3 points of A. Two readings of the last criterion are reported:
**mean rule** (mean Δnew ≥ −3) and **CI rule** (your "CIs not overlapping worse":
fail only if the whole 95% CI of Δnew lies below −3).

Reproduce:
`uv run python phase8b/run.py --seed N --stage 1` (seeds 0–7), then `--stage 2`,
then `uv run python phase8b/report.py`. This writes `out/tables.md`,
`out/summary.csv` and `heldout_vs_drift.png`.
Runtime (4 seeds in parallel, 1 torch thread each, 4-core container): stage 1 took
30–33 min per seed (12 conditions × 4 cells; one condition takes 9–58 s per cell),
and stage 2 took 8 min per seed. The full 8-seed study took ~85 min wall time. This
is well over 8a's 10-minute budget because of the 8 seeds and 14 conditions. A
single seed of the headline conditions (A, B, C, C+noise s=1) runs in about 6 min.

**Disclosures.**
- σ = 1 goes beyond the requested sweep {0.1, 0.25, 0.5}. I added it because the
  trend in the sweep was still falling at 0.5.
- The stage 2 combo was chosen from stage 1 **on the same 8 seeds** (there is no
  separate selection set). Rule: lowest held-out flips among values whose drift
  freedom stays ≥ 0.5 in every cell.
  - λ: only 0.01 qualifies; λ = 0.1 and 0.3 drop to 0.16–0.32 of C's drift.
  - σ: 1.0 is best overall, 0.5 is best inside the requested range, so both combos
    were run.

## Headline table

| graph | shift | condition | **held-out flip %** | drift freedom | Δnew vs A (pts) | Δheld vs B (pts, paired) |
|---|---|---|---|---|---|---|
| hk | 0.75 | A | **21.68 ± 2.14** | 1.52 ± 0.12 | 0.0 ± 0.0 | 19.82 ± 1.87 |
| hk | 0.75 | B | **1.86 ± 0.44** | 0.24 ± 0.01 | -5.2 ± 7.1 | 0.00 ± 0.00 |
| hk | 0.75 | C | **3.46 ± 0.60** | 1.00 ± 0.00 | -3.2 ± 3.6 | 1.60 ± 0.34 |
| hk | 0.75 | C m=1 | **2.01 ± 0.55** | 0.79 ± 0.02 | -5.7 ± 6.1 | 0.16 ± 0.65 |
| hk | 0.75 | C+noise s=0.5 | **2.35 ± 0.52** | 0.91 ± 0.04 | -3.5 ± 4.3 | 0.50 ± 0.34 |
| hk | 0.75 | **C+noise s=1** | **1.41 ± 0.43** | 0.83 ± 0.04 | -5.6 ± 4.7 | -0.44 ± 0.43 |
| hk | 0.75 | C+B l=0.01 | **2.55 ± 0.55** | 0.59 ± 0.03 | -2.2 ± 2.2 | 0.70 ± 0.35 |
| hk | 0.75 | C+noise+B s=0.5 l=0.01 | **1.93 ± 0.38** | 0.58 ± 0.04 | -5.4 ± 5.7 | 0.07 ± 0.29 |
| hk | 0.75 | C+noise+B s=1 l=0.01 | **1.09 ± 0.24** | 0.53 ± 0.02 | -5.9 ± 5.9 | -0.77 ± 0.31 |
| hk | 1 | A | **43.21 ± 3.97** | 1.98 ± 0.15 | 0.0 ± 0.0 | 41.08 ± 3.87 |
| hk | 1 | B | **2.13 ± 0.52** | 0.17 ± 0.02 | -8.6 ± 3.9 | 0.00 ± 0.00 |
| hk | 1 | C | **5.41 ± 0.64** | 1.00 ± 0.00 | -5.9 ± 5.6 | 3.28 ± 0.59 |
| hk | 1 | C m=1 | **2.56 ± 0.55** | 0.75 ± 0.04 | -9.9 ± 2.1 | 0.43 ± 0.31 |
| hk | 1 | C+noise s=0.5 | **3.12 ± 0.59** | 0.91 ± 0.03 | -7.7 ± 6.9 | 0.99 ± 0.35 |
| hk | 1 | **C+noise s=1** | **1.47 ± 0.41** | 0.82 ± 0.07 | -5.3 ± 3.6 | -0.66 ± 0.15 |
| hk | 1 | C+B l=0.01 | **3.69 ± 0.94** | 0.50 ± 0.05 | -6.8 ± 5.3 | 1.56 ± 0.49 |
| hk | 1 | C+noise+B s=0.5 l=0.01 | **2.46 ± 0.39** | 0.50 ± 0.04 | -6.8 ± 4.5 | 0.33 ± 0.35 |
| hk | 1 | C+noise+B s=1 l=0.01 | **1.22 ± 0.31** | 0.47 ± 0.05 | -8.5 ± 2.7 | -0.91 ± 0.29 |
| mesh | 0.75 | A | **18.72 ± 3.18** | 1.81 ± 0.17 | 0.0 ± 0.0 | 17.41 ± 3.08 |
| mesh | 0.75 | B | **1.31 ± 0.65** | 0.27 ± 0.03 | -5.0 ± 5.9 | 0.00 ± 0.00 |
| mesh | 0.75 | C | **2.12 ± 0.43** | 1.00 ± 0.00 | -5.5 ± 3.4 | 0.81 ± 0.49 |
| mesh | 0.75 | C m=1 | **1.06 ± 0.45** | 0.56 ± 0.04 | -7.5 ± 3.2 | -0.26 ± 0.42 |
| mesh | 0.75 | C+noise s=0.5 | **1.60 ± 0.61** | 0.94 ± 0.11 | -1.4 ± 5.7 | 0.29 ± 0.93 |
| mesh | 0.75 | **C+noise s=1** | **0.66 ± 0.49** | 0.84 ± 0.09 | -6.2 ± 5.6 | -0.66 ± 0.81 |
| mesh | 0.75 | C+B l=0.01 | **1.71 ± 0.57** | 0.60 ± 0.03 | -6.6 ± 3.7 | 0.39 ± 0.57 |
| mesh | 0.75 | C+noise+B s=0.5 l=0.01 | **1.26 ± 0.61** | 0.60 ± 0.04 | -5.1 ± 5.9 | -0.05 ± 0.67 |
| mesh | 0.75 | C+noise+B s=1 l=0.01 | **0.38 ± 0.13** | 0.57 ± 0.06 | -6.7 ± 6.7 | -0.94 ± 0.58 |
| mesh | 1 | A | **40.12 ± 4.11** | 2.43 ± 0.29 | 0.0 ± 0.0 | 38.10 ± 4.44 |
| mesh | 1 | B | **2.01 ± 0.94** | 0.18 ± 0.01 | -5.5 ± 5.2 | 0.00 ± 0.00 |
| mesh | 1 | C | **3.47 ± 0.79** | 1.00 ± 0.00 | -5.2 ± 4.2 | 1.46 ± 1.35 |
| mesh | 1 | C m=1 | **1.24 ± 0.20** | 0.52 ± 0.04 | -5.5 ± 4.0 | -0.77 ± 1.07 |
| mesh | 1 | C+noise s=0.5 | **1.84 ± 0.52** | 0.91 ± 0.05 | -3.0 ± 6.7 | -0.17 ± 1.17 |
| mesh | 1 | **C+noise s=1** | **0.80 ± 0.48** | 0.85 ± 0.04 | -3.8 ± 5.3 | -1.21 ± 1.03 |
| mesh | 1 | C+B l=0.01 | **2.63 ± 0.56** | 0.53 ± 0.03 | -4.2 ± 5.7 | 0.62 ± 1.18 |
| mesh | 1 | C+noise+B s=0.5 l=0.01 | **1.57 ± 0.50** | 0.54 ± 0.03 | -4.5 ± 4.6 | -0.44 ± 1.10 |
| mesh | 1 | C+noise+B s=1 l=0.01 | **0.68 ± 0.46** | 0.51 ± 0.04 | -6.9 ± 5.3 | -1.33 ± 0.94 |

The full table for all 16 conditions, with replay flips, absolute drift and success
flags, is in **Appendix: all conditions** below. The plot shows every condition except A, which is off-scale.

![held-out flips vs drift freedom](heldout_vs_drift.png)

*Held-out flip rate against drift freedom, per cell. Shaded: at or below B's held-out
flip rate. Dotted: half of C's drift. The success region for the first two criteria is
shaded and right of the dotted line. Bars: 95% CI over 8 seeds.*

## Verdict against the success criteria

| condition | held-out ≤ B | drift freedom ≥ 0.5 | new-task, mean rule | new-task, CI rule | **success (CI rule)** |
|---|---|---|---|---|---|
| B (reference) | – | 0/4 (0.17–0.27) | 0/4 | 3/4 | 0/4 |
| C (8a's best) | 0/4 (+0.8 to +3.3 pts) | 4/4 (by definition) | 0/4 | 4/4 | 0/4 |
| C m=0.5 | 1/4 | 4/4 (0.78–0.85) | 0/4 | 4/4 | 1/4 |
| C m=1 | 2/4 (mesh) | 4/4 (0.52–0.79) | 0/4 | 2/4 | 1/4 |
| C+noise s=0.1 / 0.25 | 0/4 | 4/4 | 0/4 | 4/4 | 0/4 |
| C+noise s=0.5 (best in requested range) | 1/4 (mesh 1.0) | 4/4 (0.91–0.94) | 2/4 | 4/4 | 1/4 |
| **C+noise s=1** (extension) | **4/4** (0.66–1.47% vs B 1.31–2.13%) | **4/4** (0.82–0.85) | 0/4 | **4/4** | **4/4** |
| C+B l=0.01 | 0/4 | 4/4 (0.50–0.60) | 1/4 | 4/4 | 0/4 |
| C+B l=0.1 / 0.3 | 4/4 | 0/4 (0.16–0.32) | 0/4 | 2/4 | 0/4 |
| C+noise+B s=0.5 l=0.01 | 2/4 (mesh) | 4/4 (0.50–0.60) | 0/4 | 4/4 | 2/4 |
| C+noise+B s=1 l=0.01 | **4/4** (0.38–1.22%) | 3/4 (hk 1.0: 0.47) | 0/4 | 3/4 | 3/4 |

- **Held-out ≤ B and ≥ half of C's drift: solved, by C+noise s=1.** It also beats B
  significantly in the paired test in 3 of 4 cells:
  - hk 0.75: −0.44 ± 0.43 points
  - hk 1.0: −0.66 ± 0.15 points
  - mesh 1.0: −1.21 ± 1.03 points
  - mesh 0.75: −0.66 ± 0.81 points (not significant)

  Replay flips stay at 0.3%, and the hinge still fires on only ~29% of buffer samples
  per step (plus ~33% of the jittered copies). In the requested σ range, nothing
  closes the gap on hk: σ = 0.5 still flips 2.35% and 3.12% against B's 1.86% and
  2.13%.
- **Within 3 points of A: under the mean rule, no anchor meets it in more than 2 of
  4 cells, and B and C meet it in none. So the extra protection is not what fails
  it.** Under the CI rule,
  C+noise s=1 passes in all 4 cells. That pass reflects wide CIs (± 3.6–5.6 points),
  not evidence of no cost (see below).

## 8a's point 5 redone with CIs: the new-task cost of anchoring

New-task accuracy relative to A, in points, paired by seed. The pooled column takes
each seed's mean over the 4 cells, then the CI over those 8 seed values. For scale,
A's new-task accuracy is 97.9 / 99.2 (hk 0.75 / 1.0) and 93.6 / 92.6 (mesh).


| condition | hk 0.75 | hk 1.0 | mesh 0.75 | mesh 1.0 | pooled (per-seed mean of 4 cells) |
|---|---|---|---|---|---|
| B | -5.2 ± 7.1 | -8.6 ± 3.9 | -5.0 ± 5.9 | -5.5 ± 5.2 | -6.1 ± 3.1 |
| C | -3.2 ± 3.6 | -5.9 ± 5.6 | -5.5 ± 3.4 | -5.2 ± 4.2 | -5.0 ± 2.7 |
| C m=0.5 | -6.1 ± 5.5 | -5.1 ± 5.0 | -6.9 ± 5.4 | -5.9 ± 3.9 | -6.0 ± 2.8 |
| C m=1 | -5.7 ± 6.1 | -9.9 ± 2.1 | -7.5 ± 3.2 | -5.5 ± 4.0 | -7.1 ± 1.6 |
| C+noise s=0.1 | -4.8 ± 5.4 | -6.5 ± 5.0 | -5.5 ± 5.7 | -6.2 ± 5.9 | -5.8 ± 2.9 |
| C+noise s=0.25 | -3.9 ± 3.7 | -9.0 ± 7.3 | -6.2 ± 4.7 | -5.2 ± 5.8 | -6.1 ± 2.4 |
| C+noise s=0.5 | -3.5 ± 4.3 | -7.7 ± 6.9 | -1.4 ± 5.7 | -3.0 ± 6.7 | -3.9 ± 3.1 |
| C+noise s=1 | -5.6 ± 4.7 | -5.3 ± 3.6 | -6.2 ± 5.6 | -3.8 ± 5.3 | -5.2 ± 2.7 |
| C+B l=0.01 | -2.2 ± 2.2 | -6.8 ± 5.3 | -6.6 ± 3.7 | -4.2 ± 5.7 | -4.9 ± 2.4 |
| C+B l=0.1 | -8.3 ± 4.0 | -10.9 ± 6.7 | -7.8 ± 6.8 | -6.3 ± 5.7 | -8.3 ± 3.6 |
| C+B l=0.3 | -9.3 ± 7.0 | -12.1 ± 6.2 | -8.4 ± 5.2 | -7.7 ± 8.1 | -9.4 ± 4.1 |
| C+noise+B s=0.5 l=0.01 | -5.4 ± 5.7 | -6.8 ± 4.5 | -5.1 ± 5.9 | -4.5 ± 4.6 | -5.4 ± 3.4 |
| C+noise+B s=1 l=0.01 | -5.9 ± 5.9 | -8.5 ± 2.7 | -6.7 ± 6.7 | -6.9 ± 5.3 | -7.0 ± 2.5 |

**8a's claim does not survive 8 seeds.** 8a found that "C m=0.1 costs ≤ 3 points,
and B and wider hinges cost up to ~1 cluster". With 8 seeds:
- Every anchor costs about 5–9 points, pooled.
- C costs −5.0 ± 2.7, and B costs −6.1 ± 3.1. The two are not distinguishable.
- Stiffer anchors cost more: C m=1 −7.1, C+B l=0.3 −9.4.
- The cheapest are C+B l=0.01 (−4.9) and C+noise s=0.5 (−3.9 ± 3.1), but no anchor's
  CI rules out a 3-point cost.
- Seeds 0–2 alone give C −5.1 in 8b, against −0.1 to −3.0 in 8a. The 3-seed estimate
  was noise.

**Why the cost is noisy (inference from the data).** The cost comes in whole new
clusters. 89% of the paired Δnew values lie within 1.5 points of a multiple of
6.25 = 100/16, that is, 0, 1, 2 or 3 of the 16 new leaves routing wrong. 31% are
about 0. So in a given seed, anchoring either lets a new cluster claim its target
cell or it doesn't. A loses one too now and then: its new-task accuracy is 93.6% in
some seeds.
- Mean cost: about 0.8–1.5 lost clusters out of 16.
- Per-seed SD: about 1 cluster.
- To tell a 1-point difference between anchors apart would take far more than 8 seeds.

## What this means

1. **The protection gap was a coverage problem, and jitter at cluster scale closes
   it.** The hinge protects only the inputs it sees. A held-out old input differs
   from the replayed ones of its leaf by within-leaf noise: per-coordinate SD 0.5,
   norm ≈ 0.5·√64 = 4 in R^64. Jitter at σ = 0.1–0.5 × leaf std covers only a small
   shell around each replayed point, and held-out flips fall slowly:
   - hk 1.0: 5.4 → 5.1 → 4.5 → 3.1%

   At σ = 1 the jittered copies are distributed like fresh draws from the leaf. The
   hinge then guards the leaf's whole input distribution, and held-out flips drop
   below B's (1.5%). Drift freedom stays at 0.82–0.85 of C's, because a hinge still
   only acts near boundaries.
2. **A pinch of B is the wrong fix.** C+B l=0.01 roughly halves drift freedom
   (0.50–0.60) and gets held-out flips only to about C m=0.5's level or worse. At λ ≥ 0.1, C+B
   simply becomes B: drift freedom 0.16–0.32, with held-out flips at or just below B's.
   The distance term protects neighbours by freezing everything. Jitter protects them
   by teaching the margin over the right input region.
3. **Combining the two adds protection and pays for it in drift and plasticity.**
   C+noise+B s=1 l=0.01 gives the lowest held-out flips of all (0.38–1.22%). But it
   halves drift freedom again (0.47–0.57), and it is the most expensive of the
   jitter variants on new tasks (−7.0 ± 2.5 pooled). C+noise s=1 alone is the better
   trade, and the recommended anchor for 8c.
4. **Plasticity has a real price, about 1 new cluster in 16, and it is the same for
   every anchor family.** It is about anchoring at λ = 0.3 per se, not about region
   vs distance. 8a's "C is nearly free" was a 3-seed artefact. The lever is λ, or
   giving new clusters targets away from protected cells; it is not the shape of the
   anchor. In 8a's pilot, λ = 1 cost 2–4 clusters.
5. **Caveats.**
   - σ = 1 lies outside the requested range.
   - Selection and evaluation used the same 8 seeds. For σ = 1 the effect on
     held-out flips is large (vs C: −1.5 to −3.9 points), so selection bias is
     unlikely to explain it. For the combo choice it might.
   - "Held-out ≤ B" compares means. The paired test is significant in 3 of 4 cells.
   - Numerics stayed clean throughout (float64): 0 NaN losses or outputs, 0
     near-edge outputs, 0 routing ties, 0 greedy stops off the Voronoi owner over all
     448 sleep runs.

## Appendix: all conditions


| graph | shift | condition | **held-out flip %** | replay flip % | drift (hyp.) | drift freedom (× C) | Δnew vs A (pts) | Δheld vs B (pts) | success (mean / CI rule) |
|---|---|---|---|---|---|---|---|---|---|
| hk | 0.75 | A | **21.68 ± 2.14** | 21.76 ± 2.20 | 1.427 ± 0.103 | 1.52 ± 0.12 | 0.0 ± 0.0 | 19.82 ± 1.87 | no / no |
| hk | 0.75 | B | **1.86 ± 0.44** | 0.48 ± 0.38 | 0.224 ± 0.012 | 0.24 ± 0.01 | -5.2 ± 7.1 | 0.00 ± 0.00 | no / no |
| hk | 0.75 | C | **3.46 ± 0.60** | 0.22 ± 0.17 | 0.942 ± 0.059 | 1.00 ± 0.00 | -3.2 ± 3.6 | 1.60 ± 0.34 | no / no |
| hk | 0.75 | C m=0.5 | **2.56 ± 0.52** | 0.16 ± 0.08 | 0.800 ± 0.041 | 0.85 ± 0.06 | -6.1 ± 5.5 | 0.71 ± 0.34 | no / no |
| hk | 0.75 | C m=1 | **2.01 ± 0.55** | 0.30 ± 0.46 | 0.743 ± 0.056 | 0.79 ± 0.02 | -5.7 ± 6.1 | 0.16 ± 0.65 | no / no |
| hk | 0.75 | C+noise s=0.1 | **3.39 ± 0.50** | 0.28 ± 0.23 | 0.925 ± 0.059 | 0.98 ± 0.04 | -4.8 ± 5.4 | 1.53 ± 0.34 | no / no |
| hk | 0.75 | C+noise s=0.25 | **3.19 ± 0.62** | 0.22 ± 0.14 | 0.906 ± 0.037 | 0.96 ± 0.03 | -3.9 ± 3.7 | 1.33 ± 0.54 | no / no |
| hk | 0.75 | C+noise s=0.5 | **2.35 ± 0.52** | 0.23 ± 0.16 | 0.857 ± 0.046 | 0.91 ± 0.04 | -3.5 ± 4.3 | 0.50 ± 0.34 | no / no |
| hk | 0.75 | C+noise s=1 | **1.41 ± 0.43** | 0.37 ± 0.20 | 0.781 ± 0.060 | 0.83 ± 0.04 | -5.6 ± 4.7 | -0.44 ± 0.43 | no / **yes** |
| hk | 0.75 | C+B l=0.01 | **2.55 ± 0.55** | 0.20 ± 0.17 | 0.550 ± 0.032 | 0.59 ± 0.03 | -2.2 ± 2.2 | 0.70 ± 0.35 | no / no |
| hk | 0.75 | C+B l=0.1 | **1.71 ± 0.45** | 0.12 ± 0.06 | 0.265 ± 0.012 | 0.28 ± 0.02 | -8.3 ± 4.0 | -0.15 ± 0.28 | no / no |
| hk | 0.75 | C+B l=0.3 | **1.44 ± 0.41** | 0.12 ± 0.08 | 0.212 ± 0.009 | 0.23 ± 0.02 | -9.3 ± 7.0 | -0.42 ± 0.27 | no / no |
| hk | 0.75 | C+noise+B s=0.5 l=0.01 | **1.93 ± 0.38** | 0.15 ± 0.09 | 0.543 ± 0.040 | 0.58 ± 0.04 | -5.4 ± 5.7 | 0.07 ± 0.29 | no / no |
| hk | 0.75 | C+noise+B s=1 l=0.01 | **1.09 ± 0.24** | 0.29 ± 0.23 | 0.498 ± 0.043 | 0.53 ± 0.02 | -5.9 ± 5.9 | -0.77 ± 0.31 | no / **yes** |
| hk | 1 | A | **43.21 ± 3.97** | 43.43 ± 3.66 | 2.655 ± 0.088 | 1.98 ± 0.15 | 0.0 ± 0.0 | 41.08 ± 3.87 | no / no |
| hk | 1 | B | **2.13 ± 0.52** | 0.31 ± 0.13 | 0.229 ± 0.016 | 0.17 ± 0.02 | -8.6 ± 3.9 | 0.00 ± 0.00 | no / no |
| hk | 1 | C | **5.41 ± 0.64** | 0.17 ± 0.12 | 1.349 ± 0.096 | 1.00 ± 0.00 | -5.9 ± 5.6 | 3.28 ± 0.59 | no / no |
| hk | 1 | C m=0.5 | **3.39 ± 0.65** | 0.09 ± 0.11 | 1.140 ± 0.060 | 0.85 ± 0.06 | -5.1 ± 5.0 | 1.26 ± 0.38 | no / no |
| hk | 1 | C m=1 | **2.56 ± 0.55** | 0.07 ± 0.05 | 1.014 ± 0.087 | 0.75 ± 0.04 | -9.9 ± 2.1 | 0.43 ± 0.31 | no / no |
| hk | 1 | C+noise s=0.1 | **5.09 ± 0.75** | 0.19 ± 0.09 | 1.326 ± 0.081 | 0.98 ± 0.03 | -6.5 ± 5.0 | 2.96 ± 0.60 | no / no |
| hk | 1 | C+noise s=0.25 | **4.46 ± 0.68** | 0.23 ± 0.16 | 1.271 ± 0.083 | 0.94 ± 0.04 | -9.0 ± 7.3 | 2.33 ± 0.48 | no / no |
| hk | 1 | C+noise s=0.5 | **3.12 ± 0.59** | 0.21 ± 0.18 | 1.228 ± 0.090 | 0.91 ± 0.03 | -7.7 ± 6.9 | 0.99 ± 0.35 | no / no |
| hk | 1 | C+noise s=1 | **1.47 ± 0.41** | 0.31 ± 0.25 | 1.101 ± 0.085 | 0.82 ± 0.07 | -5.3 ± 3.6 | -0.66 ± 0.15 | no / **yes** |
| hk | 1 | C+B l=0.01 | **3.69 ± 0.94** | 0.12 ± 0.09 | 0.679 ± 0.073 | 0.50 ± 0.05 | -6.8 ± 5.3 | 1.56 ± 0.49 | no / no |
| hk | 1 | C+B l=0.1 | **2.05 ± 0.45** | 0.10 ± 0.16 | 0.279 ± 0.020 | 0.21 ± 0.02 | -10.9 ± 6.7 | -0.08 ± 0.28 | no / no |
| hk | 1 | C+B l=0.3 | **1.66 ± 0.53** | 0.14 ± 0.05 | 0.216 ± 0.012 | 0.16 ± 0.01 | -12.1 ± 6.2 | -0.47 ± 0.27 | no / no |
| hk | 1 | C+noise+B s=0.5 l=0.01 | **2.46 ± 0.39** | 0.18 ± 0.14 | 0.675 ± 0.035 | 0.50 ± 0.04 | -6.8 ± 4.5 | 0.33 ± 0.35 | no / no |
| hk | 1 | C+noise+B s=1 l=0.01 | **1.22 ± 0.31** | 0.21 ± 0.16 | 0.636 ± 0.055 | 0.47 ± 0.05 | -8.5 ± 2.7 | -0.91 ± 0.29 | no / no |
| mesh | 0.75 | A | **18.72 ± 3.18** | 18.31 ± 3.28 | 0.802 ± 0.081 | 1.81 ± 0.17 | 0.0 ± 0.0 | 17.41 ± 3.08 | no / no |
| mesh | 0.75 | B | **1.31 ± 0.65** | 0.63 ± 0.73 | 0.118 ± 0.012 | 0.27 ± 0.03 | -5.0 ± 5.9 | 0.00 ± 0.00 | no / no |
| mesh | 0.75 | C | **2.12 ± 0.43** | 0.28 ± 0.47 | 0.444 ± 0.034 | 1.00 ± 0.00 | -5.5 ± 3.4 | 0.81 ± 0.49 | no / no |
| mesh | 0.75 | C m=0.5 | **1.54 ± 0.40** | 0.32 ± 0.44 | 0.365 ± 0.028 | 0.82 ± 0.05 | -6.9 ± 5.4 | 0.23 ± 0.49 | no / no |
| mesh | 0.75 | C m=1 | **1.06 ± 0.45** | 0.27 ± 0.44 | 0.247 ± 0.017 | 0.56 ± 0.04 | -7.5 ± 3.2 | -0.26 ± 0.42 | no / no |
| mesh | 0.75 | C+noise s=0.1 | **2.23 ± 0.50** | 0.37 ± 0.45 | 0.458 ± 0.051 | 1.03 ± 0.11 | -5.5 ± 5.7 | 0.92 ± 0.64 | no / no |
| mesh | 0.75 | C+noise s=0.25 | **1.93 ± 0.53** | 0.29 ± 0.51 | 0.429 ± 0.023 | 0.97 ± 0.07 | -6.2 ± 4.7 | 0.62 ± 0.90 | no / no |
| mesh | 0.75 | C+noise s=0.5 | **1.60 ± 0.61** | 0.50 ± 0.58 | 0.414 ± 0.044 | 0.94 ± 0.11 | -1.4 ± 5.7 | 0.29 ± 0.93 | no / no |
| mesh | 0.75 | C+noise s=1 | **0.66 ± 0.49** | 0.34 ± 0.49 | 0.372 ± 0.044 | 0.84 ± 0.09 | -6.2 ± 5.6 | -0.66 ± 0.81 | no / **yes** |
| mesh | 0.75 | C+B l=0.01 | **1.71 ± 0.57** | 0.26 ± 0.57 | 0.265 ± 0.023 | 0.60 ± 0.03 | -6.6 ± 3.7 | 0.39 ± 0.57 | no / no |
| mesh | 0.75 | C+B l=0.1 | **1.06 ± 0.50** | 0.37 ± 0.49 | 0.141 ± 0.013 | 0.32 ± 0.03 | -7.8 ± 6.8 | -0.25 ± 0.75 | no / no |
| mesh | 0.75 | C+B l=0.3 | **1.00 ± 0.54** | 0.45 ± 0.58 | 0.111 ± 0.010 | 0.25 ± 0.02 | -8.4 ± 5.2 | -0.31 ± 0.66 | no / no |
| mesh | 0.75 | C+noise+B s=0.5 l=0.01 | **1.26 ± 0.61** | 0.48 ± 0.66 | 0.266 ± 0.029 | 0.60 ± 0.04 | -5.1 ± 5.9 | -0.05 ± 0.67 | no / **yes** |
| mesh | 0.75 | C+noise+B s=1 l=0.01 | **0.38 ± 0.13** | 0.21 ± 0.16 | 0.252 ± 0.027 | 0.57 ± 0.06 | -6.7 ± 6.7 | -0.94 ± 0.58 | no / **yes** |
| mesh | 1 | A | **40.12 ± 4.11** | 39.96 ± 4.45 | 1.640 ± 0.169 | 2.43 ± 0.29 | 0.0 ± 0.0 | 38.10 ± 4.44 | no / no |
| mesh | 1 | B | **2.01 ± 0.94** | 1.09 ± 0.96 | 0.124 ± 0.010 | 0.18 ± 0.01 | -5.5 ± 5.2 | 0.00 ± 0.00 | no / no |
| mesh | 1 | C | **3.47 ± 0.79** | 0.23 ± 0.45 | 0.676 ± 0.032 | 1.00 ± 0.00 | -5.2 ± 4.2 | 1.46 ± 1.35 | no / no |
| mesh | 1 | C m=0.5 | **1.97 ± 0.45** | 0.21 ± 0.46 | 0.527 ± 0.039 | 0.78 ± 0.05 | -5.9 ± 3.9 | -0.04 ± 0.99 | no / **yes** |
| mesh | 1 | C m=1 | **1.24 ± 0.20** | 0.08 ± 0.09 | 0.350 ± 0.029 | 0.52 ± 0.04 | -5.5 ± 4.0 | -0.77 ± 1.07 | no / **yes** |
| mesh | 1 | C+noise s=0.1 | **3.52 ± 0.64** | 0.22 ± 0.45 | 0.674 ± 0.047 | 1.00 ± 0.06 | -6.2 ± 5.9 | 1.50 ± 1.21 | no / no |
| mesh | 1 | C+noise s=0.25 | **2.86 ± 0.12** | 0.07 ± 0.10 | 0.653 ± 0.026 | 0.97 ± 0.05 | -5.2 ± 5.8 | 0.84 ± 1.02 | no / no |
| mesh | 1 | C+noise s=0.5 | **1.84 ± 0.52** | 0.23 ± 0.45 | 0.615 ± 0.042 | 0.91 ± 0.05 | -3.0 ± 6.7 | -0.17 ± 1.17 | **yes** / **yes** |
| mesh | 1 | C+noise s=1 | **0.80 ± 0.48** | 0.30 ± 0.43 | 0.572 ± 0.037 | 0.85 ± 0.04 | -3.8 ± 5.3 | -1.21 ± 1.03 | no / **yes** |
| mesh | 1 | C+B l=0.01 | **2.63 ± 0.56** | 0.29 ± 0.45 | 0.360 ± 0.028 | 0.53 ± 0.03 | -4.2 ± 5.7 | 0.62 ± 1.18 | no / no |
| mesh | 1 | C+B l=0.1 | **1.33 ± 0.45** | 0.26 ± 0.44 | 0.154 ± 0.011 | 0.23 ± 0.01 | -6.3 ± 5.7 | -0.68 ± 0.97 | no / no |
| mesh | 1 | C+B l=0.3 | **1.04 ± 0.54** | 0.22 ± 0.45 | 0.114 ± 0.007 | 0.17 ± 0.01 | -7.7 ± 8.1 | -0.97 ± 0.97 | no / no |
| mesh | 1 | C+noise+B s=0.5 l=0.01 | **1.57 ± 0.50** | 0.27 ± 0.49 | 0.364 ± 0.030 | 0.54 ± 0.03 | -4.5 ± 4.6 | -0.44 ± 1.10 | no / **yes** |
| mesh | 1 | C+noise+B s=1 l=0.01 | **0.68 ± 0.46** | 0.29 ± 0.49 | 0.343 ± 0.030 | 0.51 ± 0.04 | -6.9 ± 5.3 | -1.33 ± 0.94 | no / **yes** |

