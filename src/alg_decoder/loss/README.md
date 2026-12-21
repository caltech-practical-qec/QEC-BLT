# `src/alg_decoder/loss`

The loss-aware factor graph and everything both backends read about atom loss:
the graph built from a DEM's `DemContext`, how a shot's loss flags set its
priors, the loss model, correlated two-atom loss, and the soft-conditional
merge's plan. The C kernels (`../cpu/kernels/`) and the CUDA kernels
(`../gpu/kernels/`) both run what is defined here. The package imports only
`../contract.py`, `dem_tools.context`, numpy and scipy.

## Data Flow

```
               +-------------------------------------+
               | DemContext, LossModel               |
               +-------------------------------------+
                                  |
                                  v
               +-------------------------------------+      +----------------+
               | graph.factor_graph                  | ---> | correlation.py |
               | the graph under the loss model      |      | diagnostics.py |
               +-------------------------------------+      +----------------+
                                  |
                                  v
               +-------------------------------------+
               | FactorGraph                         |
               +-------------------------------------+
                                  |
               +------------------+------------------+
               |                                     |
               v                                     v
+------------------------------+      +------------------------------+
| masking.loss_masks           |      | soft_merge.py                |
| channel_llr, wire_active     |      | twin plan                    |
+------------------------------+      +------------------------------+
               |                                     |
               v                                     v
+------------------------------+      +------------------------------+
| ladder sweep, check updates  |      | merged priors,               |
| (C or CUDA)                  |      | soft-kernel tables           |
+------------------------------+      +------------------------------+
```

- `factor_graph` splits rounds for the correlation patches (`correlation.correlate`)
  and logs once where the graph is not exact (`diagnostics.diagnose`, `warn`).
- `loss_masks(meas_lost)` gives a batch's `channel_llr` and `wire_active`; the ladder
  sweep and the check updates then run every iteration.
- The merged priors and the soft-kernel tables serve the GPU stages.

## Files

| File | Contents |
|---|---|
| `__init__.py` | Package docstring. |
| `graph.py` | `FactorGraph`, the kernels' factor graph, and its builders `factor_graph` and `graph_of` |
| `masking.py` | the frozen-mechanism convention (`BIG_LLR`, `FROZEN_THR`), `loss_masks`, and LLR-to-probability conversions |
| `loss_model.py` | `LossModel`, the loss options the graph is built under, and `require_ladder` |
| `correlation.py` | correlated two-atom loss on the graph: the round split (`correlate`) and the pairs (`Correlation`) |
| `diagnostics.py` | where a factor graph is not exact (`diagnose`, `warn`) |
| `soft_merge.py` | the soft-conditional merge: twins on the graph, the plan, the per-shot merge, the soft kernels' tables |

## Conventions

**Ladder.** Each wire (an atom from its reset to the next measurement) is a chain
of rounds in time order; a round's members are exclusive. A loss persists until the
next measurement, so a wire's state moves one way along the chain. Each BP iteration,
the ladder sweep (the paper's sweep of the loss layer) passes messages along each
chain and rewrites the open loss mechanisms' priors from the check-side evidence; the
check updates (the Pauli layer) then run on those priors.

**Masking.** The graph always holds every loss location; nothing is trimmed per
shot, so a captured CUDA graph stays valid across batches. A shot opens only
the loss mechanisms whose heralding measurement reported a loss. Every other
loss mechanism stays at `BIG_LLR` (frozen), and no kernel may write it.
"Active" means `llr < FROZEN_THR`. An open mechanism starts at its static
prior `cond_llr`; `blend_alpha = 0` decodes on that prior alone.

**Mechanism indices** are global: Pauli mechanisms first, then the DEM's loss
mechanisms, then the degenerate copies `factor_graph` appends.
