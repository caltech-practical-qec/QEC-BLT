# `scripts/bp-comparison`

Plain BP and Relay-BP on 12-round memories of the gross [[144,12,12]] code, against
the number of BP iterations, on the loss-unaware DEM, the prior-averaged DEM and the
loss-aware factor graph: plain BP under several schedules, Relay-BP over a grid of its
parameters. The paper reports the study in section "Impact of the Ladder on BP
Performance" and appendix "Comparison of Factor Graphs on a Gross-code Memory".

## Data Flow

```
                    +----------------------------------+
                    | deploy.main job=bp_comparison    |
                    | (deploy/bp_comparison.py)        |
                    +----------------------------------+
                                     |
           +-------------------------+-------------------------+
           |                         |  layer_analysis.py      |  relay_grid.py
           v                         v                         v
+----------------------+  +----------------------+  +----------------------+
| data/                |  | data_layers/         |  | data_relay/          |
+----------------------+  +----------------------+  +----------------------+
           |                         |                         |
           v                         v                         v
+----------------------+  +----------------------+  +----------------------+
| plot_bp.py           |  | plot_layers.py       |  | relay_tune.py        |
+----------------------+  +----------------------+  | plot_relay_tune.py   |
                                                    +----------------------+
                                                               |  --csv
                                                               v
                                                    +----------------------+
                                                    | latex_relay_table.py |
                                                    | plot_relay_bands.py  |
                                                    +----------------------+
```

- `layer_analysis.py plan` and `relay_grid.py` write launch scripts that run their
  `job=bp_comparison` commands through `launch_parallel.sh`.
- `plot_layers.py` also reads `data/`. `relay_tune.py --csv` writes the comparison
  CSV; `plot_relay_tune.py` reads `data_relay/` and joins the picks of `relay_tune.py`.

Each run writes one JSON file of correct and wrong accepts per variant, basis
and checkpoint; a relay run with `job.per_shot=true` also writes a per-shot
`*_shots.npz` beside it. The `*_shots.npz` files are not committed: rerun the
grid's launch script (same seeds, same shots) before `relay_tune.py`.

## Files

| File | Contents |
|---|---|
| `data/` | Plain BP on the colored sub-layers, every variant, three noise points, both circuits |
| `data_layers/` | Plain BP under the other schedules: flooding, time slices, a finer colored cut, serial |
| `data_relay/` | The Relay-BP grid at one noise point, both circuits |
| `plot_bp.py` | Convergence, wrong accepts and LER among converged shots against iterations, from `data/` |
| `layer_analysis.py` | Status of the schedule comparison and the launch script that tops it up to N shots per curve |
| `plot_layers.py` | The schedule comparison's plots, from `data_layers/` and `data/` |
| `relay_grid.py` | The Relay-BP parameter grid and its launch script |
| `relay_tune.py` | Picks per LER ceiling from the grid's per-shot results; `--csv` writes the comparison table |
| `latex_relay_table.py` | The comparison CSV as one LaTeX table per circuit |
| `plot_relay_bands.py` | The comparison CSV as convergence against LER bands, per circuit |
| `plot_relay_tune.py` | Every configuration's convergence against LER, with the picks joined |
| `launch_parallel.sh` | Runs several `job=bp_comparison` commands on Modal on one typed `yes` |

Plots are written to `plots/`, created on first use.

## Conventions

- Variants and the paper's names: `lossless` BP decodes on the loss-unaware DEM (it is
  built on the same DEM as `ladder` BP but sees no loss flags, so every loss mechanism
  stays frozen and only the Pauli mechanisms remain), `loss` BP on the prior-averaged
  DEM (the `linear` loss model of `map_to_context`), `ladder` BP on the loss-aware
  factor graph. All three decode the same shots on one seed.
- Circuits: `memory` (standard syndrome extraction), `onebit4` (one-bit
  teleportation every 4 rounds), `knill4` (Knill teleportation every 4 rounds).
- Schedules: `job.layers=colored` is the paper's colored sub-layers; a number slices
  the detector order into that many time slices.
- A noise point `dep{d}_loss{d}` sets the Pauli rate and the loss rate to `d`;
  the paper's p is `2d`.
- A shot is accepted at checkpoint N when BP's hard decision reproduces the
  detector values at some check up to N (latched); the LER among converged shots
  is wrong / accepted.

## Usage

```
python -m deploy.main job=bp_comparison launcher=modal job.circuit=onebit4 \
    job.dep=0.002 job.loss=0.002 job.shots=500000 job.layers=colored \
    'job.variants=[loss,ladder,lossless]' job.seed=0 job.tag=seed0
python scripts/bp-comparison/plot_bp.py --layers colored --patches

python scripts/bp-comparison/relay_grid.py --name grid3 --seed 4000 \
    --shots 100000 --parts 6 --out-dir runs/data_relay > runs/launch_grid3.sh \
    && sh runs/launch_grid3.sh
python scripts/bp-comparison/relay_tune.py --data runs/data_relay \
    --variants loss,ladder --csv runs/relay.csv
python scripts/bp-comparison/latex_relay_table.py --csv runs/relay.csv \
    --out runs/relay_table.txt
```

The settings of `job=bp_comparison` are in `deploy/conf/job/bp_comparison.yaml`.
The plotting scripts need matplotlib.
