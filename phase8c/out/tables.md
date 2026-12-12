## Step 0: exact coordinates, no encoder (reach %, by device radius)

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

## Contract and oracle chain routing (exact addresses)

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

## Encoders: global address vs waypoint chain

| graph | encoder | test acc % | reachable % (acc ≥ 90%) | reachable % (acc ≥ 50%) | acc shallow (r ≤ 7) % | acc deep (r > 7) % | deep − shallow (pts) |
|---|---|---|---|---|---|---|---|
| hk | global address (8a, uncapped) | 62.0 ± 2.5 | 57.0 ± 2.2 | 63.1 ± 3.0 | 98.8 ± 0.8 | 45.0 ± 2.9 | -53.8 ± 2.8 |
| hk | waypoint chain | 99.9 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.9 ± 0.1 | -0.1 ± 0.1 |
| mesh | global address (8a, uncapped) | 14.2 ± 3.7 | 13.9 ± 3.8 | 14.5 ± 3.6 | 88.6 ± 11.9 | 7.0 ± 4.1 | -81.5 ± 14.3 |
| mesh | waypoint chain | 96.2 ± 2.7 | 96.3 ± 3.2 | 96.9 ± 2.6 | 92.2 ± 9.0 | 96.7 ± 2.2 | 4.5 ± 7.4 |

seeds: [0, 1, 2, 3, 4, 5, 6, 7]

## Target cell margins vs accuracy (targets pooled over seeds)

| graph | min margin of exact chain | targets | chain acc % | level-1 wrong % | global-address acc % |
|---|---|---|---|---|---|
| hk | [1.0, 2.0) | 377 | 99.9 | 0.0 | 56.8 |
| hk | [2.0, inf) | 135 | 100.0 | 0.0 | 76.6 |
| mesh | [1.0, 2.0) | 502 | 96.2 | 3.6 | 12.5 |
| mesh | [2.0, inf) | 10 | 99.9 | 0.1 | 99.9 |

## Per-level error and propagation (waypoint chain, held-out test inputs)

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

## Sleep with chained addresses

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
