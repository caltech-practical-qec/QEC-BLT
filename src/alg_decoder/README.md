# `src/alg_decoder`

The algorithmic decoders of the paper: BP and Relay-BP on the loss-aware factor
graph (the ladder graph of each wire joined to the Pauli checks), a Gurobi
integer program as a last-resort fallback, and the cascades of stages that
combine them. A decoder is a config (which stages, in which order, with which
settings) applied to one DEM.

## Data Flow

```
                          +-------------------------------------+
                          | stim circuit                        |
                          | (QEC-Atom context)                  |
                          +-------------------------------------+
                                             |  problem.py (DEM map cache)
                                             v
                          +-------------------------------------+
                          | DemContext                          |
                          +-------------------------------------+
                                             |
                                             v
+------------------+      +-------------------------------------+
| config.Config    | ---> | decoder.Decoder                     |
| (configs/*.json) |      | factor graph under the loss model   |
+------------------+      +-------------------------------------+
                                             |
                                             v
+------------------+      +-------------------------------------+
| det_values,      | ---> | protocol.ShotBatch                  |
| meas_lost        |      | masked priors (loss/masking.py)     |
+------------------+      +-------------------------------------+
                                             |
                                             v
                          +-------------------------------------+
                          | escalate                            |
                          | each stage passes the rest on       |
                          +-------------------------------------+
                                             |  accepted shots
                                             v
                          +-------------------------------------+
                          | CascadeResult                       |
                          | corrections, accepting stage, stats |
                          +-------------------------------------+
```

- `problem.py` builds the DEM map once per circuit structure (disk cache) and from it
  the `DemContext`; for a stream, a template `WindowPlan` with one `DemContext` per
  window kind.
- The stages run on the GPU (`gpu/`), on the CPU (`cpu/`) or as the integer program
  (`ip.py`); a shot no stage accepts is failed.
- Predicted observables: `L @ correction mod 2`.

`full_shot.AlgFullShotDecoder` runs this on whole shots. `window.AlgWindowDecoder`
holds one `Decoder` per window kind, masks each window's priors under its own
context, and commits a correction that gives the logical flips and the next
window's imprint. Both satisfy the decoder protocols of `src/decoder_eval`
structurally, without importing it.

## Files

| File | Contents |
|---|---|
| `__init__.py` | Package docstring; re-exports nothing. |
| `config.py` | `Config` (`DecoderConfig` + `ExecutionConfig`), its strict JSON form, `named`, `cut`, `digest`. |
| `decoder.py` | `Decoder` on one `DemContext`; the cascade loop `escalate` and its `CascadeResult`. |
| `protocol.py` | The stage contract (`ShotBatch` in, `StageOut` out), `to_obs`, the IP warm-start hint, the per-shot record. |
| `contract.py` | Constants the kernels are compiled with or bounded by. |
| `problem.py` | QEC-Atom contexts to a `DemContext` or a template `WindowPlan`; the DEM map cache. |
| `full_shot.py` | `AlgFullShotDecoder`: a config on whole shots. |
| `window.py` | `AlgWindowDecoder`: a config on the windows of a stream; window priors and commit. |
| `ip.py` | The minimum-weight integer program (Gurobi) behind the `ip` stage. |
| `gurobi_lock.py` | A file lock so one process per machine solves IPs at a time. |
| `schedule_cost.py` | The latency model: a GPU stage's schedule priced as an FPGA would run it. |
| `flops.py` | The op-count model and the work records of the CPU stages. |
| `device.py` | Free cupy's pooled device memory between decoder builds. |
| [`stages/`](stages/README.md) | The stage kinds, their registry, and the build from a config. |
| [`gpu/`](gpu/README.md) | BP and Relay-BP on the GPU, their stage, the CUDA kernels. |
| [`cpu/`](cpu/README.md) | The CPU BP engine and strategies, its stage, the C kernel. |
| [`loss/`](loss/README.md) | The loss-aware factor graph, loss masking, loss model, soft merge. |
| [`dem_tools/`](dem_tools/README.md) | A stim circuit with atom loss to its `DemContext`; window plans. |
| [`configs/`](configs/README.md) | The shipped decoder configurations. |

## Conventions

- **Terms.** A *stage* is one algorithm (its *kind*, e.g. `gpu_bp`) with all
  its *knobs* stated. A *cascade* is an ordered list of stages: each stage
  accepts the shots it is confident about and passes the rest on; a shot no
  stage accepts is *failed* and gets the zero correction. A stage's *read* is
  its iteration cap, the read point of the paper.
- **The loss blend** (`blend_alpha`) belongs to the decoder: the batch masking
  and every stage follow it (0 masks the loss mechanisms; above 0 the ladder
  runs at that blend, 1 being the pure ladder).
- **Columns.** Stages work in the factor graph's columns, which add degenerate
  copies of mechanisms on several ladder nodes; the decoder's inputs and
  outputs are in the DEM's own mechanisms.
- **Layering.** The core (`decoder`, `config`, `stages/`, `gpu/`, `cpu/`,
  `loss/` and the leaf modules) imports only itself, its numerical libraries
  and `dem_tools.context`; never stim or QEC-Atom. `dem_tools/` imports nothing
  else of the package. The adapters (`problem`, `window`, `full_shot`) may
  import everything. `tests/test_import_boundaries.py` enforces this.
- **Environment variables.** `QEC_DEM_CACHE` (DEM map cache directory),
  `QEC_T1_CHUNK_SCALE` and `QEC_BP_LANE_MOVE` (GPU execution choices that never
  change a decode), `QEC_GUROBI_LOCK` (the Gurobi lock file).

## Usage

```python
from alg_decoder import config
from alg_decoder.decoder import Decoder
from alg_decoder.full_shot import AlgFullShotDecoder

cfg = config.named("tuned")
dec = Decoder(cfg, dem)                    # dem: a DemContext
out = dec.decode(det_values, meas_lost)    # out.obs [n_shots, n_obs]

full = AlgFullShotDecoder(cfg, full_shot_context)
obs, accepted, seconds = full.predict(input_data)
```
