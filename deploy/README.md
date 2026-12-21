# `deploy`

The Hydra entry point that runs the paper's jobs: dataset generation, evaluation of a
decoder cascade, latency measurement, the BP comparison study and checkpoint upload,
either on this host or on Modal. It composes a job, a dataset, a cascade and a
launcher, builds the QEC-Atom context and the cascade's decoders (`src/alg_decoder`,
`src/ml_decoder`), and hands the decoding to `src/decoder_eval`.

## Data Flow

```
                +-------------------------------------+
                | main.py (python -m deploy.main)     |
                | compose conf/, pick the launcher    |
                +-------------------------------------+
                                   |
                +------------------+------------------+
                |  launcher=local                     |  launcher=modal
                v                                     v
+--------------------------------+    +--------------------------------+
| this host                      |    | modal_app.py                   |
| rank 0, or one subprocess      |    | orchestrate (CPU) maps run     |
| per GPU                        |    | (GPU, one per rank)            |
+--------------------------------+    +--------------------------------+
                |                                     |
                +------------------+------------------+
                                   |
                                   v
                +-------------------------------------+
                | jobs.py                             |
                | eval_rank, latency, datagen         |
                +-------------------------------------+
                                   |
                                   v
                +-------------------------------------+
                | build.py                            |
                | QEC-Atom context, cascade entries   |
                +-------------------------------------+
                                   |
                                   v
                +-------------------------------------+
                | decoder_eval                        |
                | decode parts, write shards, reduce  |
                +-------------------------------------+
                                   |
                                   v
                +-------------------------------------+
                | run directory                       |
                +-------------------------------------+
```

- `launcher=modal`: `main.py` prints the plan and calls `modal_app.submit` after a
  typed `yes`. For `job=datagen`, a CPU driver (`datagen`) maps `datagen_shards`
  over worker containers.
- Run directory: `provenance.json`, `shard_*.npz`, `summary.json`,
  `failed_shots.npz`, `unaccepted_shots.npz`, `acceptance.npz` (full shots),
  `latency.json`, `resources_*.json`.

## Files

| File | Contents |
|---|---|
| `__init__.py` | Sets `PYTORCH_CUDA_ALLOC_CONF` before torch initializes CUDA. |
| `main.py` | Command line: composes the config, runs locally or prints the Modal plan and submits after confirmation. |
| `jobs.py` | The eval, latency and local datagen jobs, the Gurobi license setup, and `provenance.json`. |
| `build.py` | Contexts, cascade entry builders (`alg_stages`, `alg_block`, `ml_stage`), the device budget, provenance records, and the BP and relay decoders of the BP comparison. |
| `keys.py` | Per-entry keys of what decides a full-shot entry's answer. |
| `reuse.py` | Finds a finished run whose leading cascade entries a full-shot eval can reuse. |
| `datagen.py` | Sharded, resumable dataset generation for Modal. |
| `checkpoints.py` | Compares the ML checkpoint files a run needs with the checkpoint Volume. |
| `resources.py` | Resource profile sampler (GPU, CPU, memory) and its per-run merge. |
| `modal_app.py` | The Modal app: image, Volumes, functions, `submit`. The only module that imports `modal`. |
| `bp_comparison.py` | `job=bp_comparison`: plain BP or Relay-BP read at fixed iterations on the prior-averaged DEM, the loss-aware factor graph and the loss-unaware DEM (variants `loss`, `ladder`, `lossless`; [`scripts/bp-comparison/README.md`](../scripts/bp-comparison/README.md)). |
| `conf/` | Hydra config groups, below, and `config.yaml`, the defaults and top-level keys. |

## Config Groups

| Group | Each file defines | Names |
|---|---|---|
| `job` | One job and its settings: `eval`, `latency`, `datagen`, `upload` (Modal only), `bp_comparison`. | The job's name. |
| `data` | One dataset: code, shape (`stream` or `full_shot`), circuit params, noise rates, path below `data_root`, shot count and seed. | `<code>[_prod]_<circuit>_r<rounds>[_dep<rate>]_lossy_<basis>`; `prod` marks the datasets of the paper's evaluation. |
| `cascade` | One decoder cascade, the paper's algorithmic-neural decoder stack: its shape, window units and an ordered list of entries, each a builder call of `build.py`. Window cascades decode the prologue and epilogue windows, which the ML decoder does not decode, with BP+IP: the Relay-BP stage, then a CPU fallback ending in the integer program. | `<entries>_window_lossy` or `<entries>_full_shot_lossy`; `ml5_relay<N>ms_ml` is BLT-*N* (ML pre-filter, Relay-BP read up to N ms, ML fallback), `bp_relay<N>ms_ml` is BP*N*+ML, `ml_only` the ML-only decoder. |
| `launcher` | Where the job runs: `local` (GPU list) or `modal` (GPU type, containers, limits, retries, Secret). | The launcher's name. |

## Conventions

- Run from the repository root. ML config paths are resolved against it, and an ML
  config name interpolates the basis (`..._mem${data.params.memory_basis}_...`).
- Noise rates in a data config are per channel, idle channels at a tenth. The
  paper's p, an operation's budget split equally between Pauli error and atom loss,
  is twice the per-channel rate.
- Resume: `job.part_items` cuts a rank's items into parts, each written as a shard
  once decoded. Rerunning with the same `hydra.run.dir` skips the written parts; a
  Modal rank also saves the part it decodes every `launcher.checkpoint_s` seconds.
- Reuse: with `job.reuse=true`, a full-shot eval takes its leading entries from a
  finished sibling run with the same commits and dataset and decodes only the
  shots those entries rejected (`reuse.py`).
- A Modal container has no `.git`: the submitting host's git record travels in the
  config and is written into `provenance.json`.

## Usage

Datasets are read from `<data_root>/<data.path>`; `data_root` defaults to
`$DECODE_DATA_ROOT`, else `data/precomputed`. Runs go to
`runs/<job>/<data>/<cascade>/<time>/`.

```bash
python -m deploy.main job=datagen data=<data>                       # sample a dataset
python -m deploy.main job=eval data=<data> cascade=<cascade>        # decode it
python -m deploy.main job=eval ... launcher.gpus=[0,1]              # one rank per GPU
python -m deploy.main job=latency data=<data> cascade=<cascade>     # batch 1 timings
python -m deploy.main job=eval data=<data> cascade=<cascade> launcher=modal
```

`launcher=modal` prints a plan (containers, worst-case GPU-hours, shas, checkpoint
files) and submits only after `yes` is typed on a terminal. On Modal it uses:

- the Volumes `qec-blt-checkpoints`, `qec-blt-runs` and the data Volume
  `qec-blt-eval-data` (or the one `$DECODE_DATA_VOLUME` names when the command
  starts). All three are created when missing; `submit` uploads the needed
  checkpoint files, and `job=datagen launcher=modal` samples datasets onto the data
  Volume;
- a `modal.Secret` named `gurobi-wls` holding a Gurobi WLS license as
  `GRB_WLSACCESSID`, `GRB_WLSSECRET` and `GRB_LICENSEID`, for the IP stage. It is
  not created automatically; name another with `launcher.gurobi_secret=<name>`, or
  pass `launcher.gurobi_secret=null` for a cascade without an IP stage.
