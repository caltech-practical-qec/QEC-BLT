# `src/alg_decoder/gpu/kernels`

CUDA kernels of the GPU BP and Relay-BP decoders, and the Python that assembles,
compiles and launches them. The CUDA lives in plain `.cuh` files under `cuda/`;
`sources.py` concatenates a block of `#define`s with the files a module needs, and
cupy compiles the text at runtime (`RawModule`). The decoders that launch the check
and variable kernels are `../bp.py` and `../relay.py`; the loss sweep's launches are
in `sweep.py`.

## Data Flow

```
                +-------------------------------------+
                | cuda/*.cuh                          |
                | with ladder_rules.h and patch.h     |
                +-------------------------------------+
                                   |
                                   v
                +-------------------------------------+
                | sources.py                          |
                | header() #defines, then the files   |
                +-------------------------------------+
                                   |
          +------------------------+------------------------+
          |  bp_source             |  relay_source          |  sweep_source
          v                        v                        v
+--------------------+   +--------------------+   +--------------------+
| GpuBP              |   | GpuRelayBP         |   | LadderSweepGpu     |
| (../bp.py)         |   | (../relay.py)      |   | (sweep.py)         |
+--------------------+   +--------------------+   +--------------------+
```

- The modules inline `../../cpu/kernels/ladder_rules.h` and `patch.h`.
- Module assemblers: `BP_BASE`, `BP_LATCH` and `bp_source(...)`; `RELAY_BASE`,
  `RELAY_LATCH` and `relay_source(...)`; `sweep_source(...)`.

| Module | Compiled by | Files |
|---|---|---|
| `BP_BASE` | `GpuBP`, once | `residual`, `bp` |
| `BP_LATCH` | `GpuBP`, latch on | `bp_latch` |
| `bp_source` | `GpuBP`, per graph | `check_min_sum`, `check_sum_product`, `bp_resync` |
| `RELAY_BASE` | `GpuRelayBP`, once | `residual`, `relay` |
| `RELAY_LATCH` | `GpuRelayBP`, latch on | `relay_latch` |
| `relay_source` | `GpuRelayBP`, per graph | `check_min_sum`, `relay_var` |
| `relay_source(quant=...)` | `GpuRelayBP`, fixed-point messages | `quant`, `check_min_sum`, `relay_var`, `relay_quant` |
| `sweep_source` | `LadderSweepGpu`, per factor graph | `sweep` (+ `ladder_rules.h`, `patch.h`) |

## Files

| File | Contents |
|---|---|
| `__init__.py` | Package docstring. |
| `sources.py` | `load` (includes expanded), `header`, and the module assemblers above |
| `common.py` | launch geometry, the frozen pin's values, graph tables and layer schedules, CUDA graph capture, `GraphBundleCache` |
| `quant.py` | `MessageQuant` (fixed-point relay messages), `SweepQuant` (fixed-point sweep), `round_strength` |
| `sweep.py` | `LadderSweepGpu`: the factor graph on the device, wire lists, widths, and the sweep's launches |
| `sweep_soft.py` | device tables of the soft-conditional merge, one entry per graph edge |
| `sweep_patch.py` | device tables and per-lane state of the correlation patches |
| `cuda/check_min_sum.cuh` | min-sum check update of a layer: one check per block, shot per lane, edges sliced over warps |
| `cuda/check_sum_product.cuh` | sum-product check update, same shape, log-tanh domain |
| `cuda/residual.cuh` | per (check, shot) violation flag and per-shot violated-check count |
| `cuda/bp.cuh` | BP's buffer zeroing and hard decision |
| `cuda/bp_resync.cuh` | BP's re-sync of a layer's touched variables, two launch layouts |
| `cuda/bp_latch.cuh` | BP's latch of a lane's first syndrome-satisfying decision |
| `cuda/relay.cuh` | Relay-BP's correction weight and leg selection (quorum) |
| `cuda/relay_var.cuh` | Relay-BP's re-sync and memory term |
| `cuda/relay_latch.cuh` | Relay-BP's per-leg latch |
| `cuda/quant.cuh`, `cuda/relay_quant.cuh` | fixed-point rounding macros and the priors' rounding |
| `cuda/sweep.cuh` | the loss sweep: chain and one-round kernels, with soft, patch and fixed-point sections |

## Conventions

- **No GPU at import.** Importing any module here needs no GPU: cupy is imported only
  where a module is compiled or an array uploaded.
- **Buffers.** Per-mechanism device buffers are `[n_mech, n_lanes]`, indexed
  `col * B + b`, one lane per shot.
- **One check kernel per rule.** BP and Relay-BP compile the same min-sum kernel; their
  differences (check offset, 64-bit indexing, unrolled edge loops, launch bounds) are
  `#define` switches set by `sources.header`.
- **Sweep sections.** `cuda/sweep.cuh` runs the decoder's `FactorGraph` as given (its
  CSR arrays). The soft merge, the correlation patches and fixed point are compile-time
  sections (`SWEEP_SOFT`, `SWEEP_PATCH`, `SWEEP_QUANT`); a decode compiles only the
  sections it uses. The message rules and the patch arithmetic are the C sweep's
  `ladder_rules.h` and `patch.h`, compiled as device functions, so the GPU and CPU
  sweeps share one text.
- **No loss imports.** Nothing here imports `../../loss/` or `dem_tools.context`
  (`tests/test_import_boundaries.py`). The freeze threshold arrives as the `frozen_thr`
  argument, and the factor graph and its correlated pairs as plain arrays on an object
  (`sweep.SweepGraph`, `sweep_patch.PatchPlan`).
- **Includes are expanded in Python.** cupy's compile cache keys on the source text, so
  `sources.load` inlines each `#include` itself; an edited header never reuses a stale
  binary.
- **Whole kernels, not shared device functions.** The two check kernels repeat a few
  statements instead of calling shared `__forceinline__` functions, which compile to
  different PTX. A refactor must leave every kernel's floating-point results unchanged.
- **Checking a change.** `tests/cuda_ptx.py` compiles a source to PTX with NVRTC and no
  GPU; a change meant to leave the kernels alone shows identical PTX.
  `tests/cuda_host.py` compiles the sweep as host C++ so it can be compared with the C
  sweep without a GPU.
