# `tests`

The test suite of QEC-BLT. Each subdirectory mirrors a source package: the
decoder's kernels against exact enumeration on small factor graphs, its stages,
windows and adapters, the evaluation package, the ML decoders, the deployment
jobs and the analysis scripts. The top-level tests check the import rules
between packages, the installed environment and the packaging.

## Files

| File | Contents |
|---|---|
| `alg_decoder/` | tests of `src/alg_decoder/` (kernels, CPU and GPU decoders, loss model, stages, DEM tools and windows, adapters) |
| `decoder_eval/` | tests of `src/decoder_eval/`, on tiny datasets written in the test |
| `ml_decoder/` | tests of `src/ml_decoder/` |
| `deploy/` | tests of `deploy/`: configs, builders, jobs and launchers, with fake decoders |
| `scripts/` | tests of `scripts/` |
| `data/` | `data/dems/`: the five committed DEM fixtures of gross-code memories, each a noisy stim circuit and its saved `DemContext` |
| `configs/` | decoder configs used only by tests (data, read by `local_configs.py`) |
| `conftest.py` | session setup (run from the repository root, mark `cupy` tests `gpu`, free device memory) and shared fixtures |
| `gpu_gate.py` | `require_cupy`: skip without a GPU, fail on a GPU host without cupy |
| `decode_contexts.py` | the DEMs decoder tests run on: committed fixtures, gross144 memories through the DEM map cache, small Steane memories |
| `window_layouts.py` | memory points, DEM directories, window layouts and plans; the paper's stream template |
| `legacy_specs.py` | expands sparse stage specs and flat CPU-stack keys into full decoder configs, stages and decoders |
| `local_configs.py` | loads the test-only configs in `configs/` |
| `cpu_batch.py` | decodes a batch through a `CpuEngine`'s strategies as a cascade of CPU stages |
| `cuda_host.py` | compiles the GPU sweep's CUDA source as host C++; a stand-in `cupy` |
| `cuda_ptx.py` | compiles CUDA source to PTX with NVRTC, no device needed |
| `graph_sweeps.py` | one factor graph's C ladder sweeps, plain and correlation-patched |
| `ladder_dems.py` | hand-built general `DemContext`s, from ladder nodes or from locations |
| `sweep_cases.py` | random wires for the sweep tests and an exact soft-merge reference |
| `relay_orders.py` | a GPU relay's check order per captured iteration |
| `test_import_boundaries.py` | import rules between packages and the decoder's layer order |
| `test_environment.py` | torch and cupy in one process; QEC-Atom submodule source and pin |
| `test_dependency_floors.py` | dependency lower bounds against QEC-Atom's |
| `test_gitignore.py` | `.gitignore` ignores no tracked file |
| `test_static_checks.py` | ruff, strict mypy, and the ruff pin |
| `test_wheel.py` | the wheel's contents and the CPU kernel's build command |
| `test_cuda_host.py` | `cuda_host`'s build cache |

## Conventions

- **Markers** (defined in `pyproject.toml`). `slow`: exact-equality gates and
  end-to-end counts too costly for the default run. `gpu`: needs a CUDA device; added
  automatically to every test that takes the `cupy` fixture. Without cupy such a test
  skips on a host with no GPU and fails on a host with one.
- **DEMs.** Only the fixtures in `data/dems/` are committed; tests build any other DEM
  on demand through the DEM map cache (`alg_decoder.problem.dem_map`, location set by
  `$QEC_DEM_CACHE`).

## Usage

From the repository root:

```bash
# CPU only
CUDA_VISIBLE_DEVICES="" pytest tests -m "not slow and not gpu"
# default run, on one GPU
CUDA_VISIBLE_DEVICES=<card> pytest tests -m "not slow"
# full suite, including the slow gates
CUDA_VISIBLE_DEVICES=<card> pytest tests
```

`scripts/run_slow_gates.sh` runs only the `slow` tests and logs a summary line.
