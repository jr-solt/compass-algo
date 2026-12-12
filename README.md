# compass

Experiments in **coordinate-based graph routing**: give every node coordinates,
then route by greedily moving to the neighbour closest to the target - no routing
tables, no global search. The project started with Euclidean layouts of road
networks, moved to hyperbolic embeddings of scale-free and Internet graphs, and ends
with an application: a neural network whose synapses are greedy routes.

## Main results

**Memoryless greedy routing on the real Internet graph.** A 3D Poincaré-ball
version of the Sarkar tree embedding with Bläsius et al.'s degree-adaptive edge
lengths (`sarkar_nd_coords(adj, dim=3, adaptive=True)`, "s3d-ada") delivers
**100% of queries by strict memoryless greedy on CAIDA's AS graph at stretch
1.09**, built and stored in plain float64 (Phase 6e). Context, from the positive
control in Phase 6h: Bläsius et al.'s 2D method reaches the same result in float64
when built in native polar coordinates, so the 3D construction is an alternative
representation rather than a precision advantage.

**Where float64 greedy routing breaks.** Deep trees fail at a hyperbolic *radius*
r* ~ 37 (~53 ln 2) in both the Poincaré-ball and polar representations: the ball
cannot store points beyond it, polar cannot resolve sibling directions beyond it.
Bidirectional greedy recovers most failures, because ascending toward the root
never needs fine angles (Phase 6i).

**A neural network on greedy routes.** Neurons on devices, synapses as
(address, weight) pairs, spikes forwarded greedily with table-free multicast.
Learning works by rewiring from traffic; it self-repairs after device failures
without rebuilding anything; it costs ~2.5-5x the header bit-hops of table-based
spike routing. Full write-up: [`docs/neural-overlay.md`](docs/neural-overlay.md)
(Phases 7a-7i).

Everything, including dead ends, negative results and corrections, is logged
phase by phase in [`graph_routing_experiment_notes.md`](graph_routing_experiment_notes.md).

## Layout

| Path | Contents |
|---|---|
| `src/compass/embedding/` | Embeddings: Sarkar 2D/nD (`sarkar.py`), Bläsius adaptive in polar float64 (`blasius.py`), clock coordinates, layouts, pivot MDS |
| `src/compass/routing/` | Greedy (strict and with backtracking), bidirectional greedy, A*, Dijkstra, clock routing |
| `src/compass/geometry/` | Euclidean and hyperbolic distances |
| `experiments/` | One script per phase (`phaseNx_*.py`), plus demos and diagnostics |
| `notebooks/` | Findings notebooks for Phases 1-6e |
| `docs/` | Write-ups |
| `tests/` | Test suite |

## Running

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest -q                                      # test suite
uv run python experiments/fetch_data.py               # Athens road graph, into data/
uv run python experiments/phase6e_adaptive.py         # the CAIDA result (needs the file below)
cd experiments && uv run python phase7a_neural_overlay.py   # e.g. the neural overlay
```

The CAIDA AS graph (`as-caida20071105.txt`, from SNAP's CAIDA AS Relationships
dataset) goes in `data/`; the Phase 6d notes give the fetch command. Each experiment
script's docstring describes its setup and where it writes results (`results/`,
git-ignored, like `data/`). The Phase 7 scripts use synthetic graphs and need no
data.

## License

MIT - see [`LICENSE`](LICENSE).
