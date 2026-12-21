# `src/alg_decoder/cpu/kernels`

The C kernel behind the CPU BP legs: a check-serial ("layered") min-sum BP in float32,
the ladder sweep it runs for loss inference, and the sweep's correlation-patched copy.
All `.c` files compile into one per-machine library, loaded with ctypes.

## Data Flow

```
              +-----------------------------------+
              | ladder_rules.h, ladder_graph.h,   |
              | patch.h, ladder_sweep_common.h    |
              +-----------------------------------+
                                |
              +-----------------+-----------------+
              |                                   |
              v                                   v
+----------------------------+      +----------------------------+
| checkserial_bp.c           |      | ladder_sweep.c             |
| BP, mem relay, ladder loop |      | ladder_sweep_patched.c     |
+----------------------------+      +----------------------------+
              |                                   |
              +-----------------+-----------------+
                                |  gcc
                                v
              +-----------------------------------+
              | libcheckserial_bp.so              |
              +-----------------------------------+
                                |  ctypes
                                v
              +-----------------------------------+
              | checkserial_bp.py                 |
              | ladder_graph.py, patch_graph.py   |
              +-----------------------------------+
                                |
                                v
              +-----------------------------------+
              | ../bp.py                          |
              +-----------------------------------+
```

- `ladder_sweep_common.h` serves the two sweeps only; `patch.h` serves
  `checkserial_bp.c` and the patched sweep.
- `../bp.py` holds the BP legs that call the library.

## Files

| File | Contents |
|---|---|
| `__init__.py` | Package docstring; re-exports `alpha_schedule`. |
| `checkserial_bp.c` | Check-serial min-sum BP, the mem relay, the ladder loop; the four decode entry points |
| `ladder_sweep.c` | The ladder sweep `ladder_sweep_all` on the factor graph |
| `ladder_sweep_patched.c` | The same sweep with correlation patches, the patch steps, `ladder_scratch_floats` |
| `ladder_sweep_common.h` | Static helpers both C sweeps share: a round's members gathered and scattered |
| `ladder_rules.h` | Every message-passing equation, shared with the CUDA kernels |
| `ladder_graph.h` | `LadderGraph`: the factor graph's CSR arrays as the sweeps read them |
| `patch.h` | The correlation patch factor (correlated two-atom loss), shared with the CUDA sweep |
| `checkserial_bp.py` | ctypes binding: `load_lib`, pointer types, `head_args`, sweep test entries, `alpha_schedule` |
| `ladder_graph.py` | One shot's `LadderGraph` and the sweep's scratch |
| `patch_graph.py` | One shot's `PatchGraph` |

## Build

Rebuild after any `.c` or `.h` change and on a fresh clone; a stale library decodes
differently without an error (a changed struct layout is refused at load,
`LADDER_GRAPH_ABI`).

```bash
cd src/alg_decoder/cpu/kernels
gcc -O3 -ffast-math -march=native -shared -fPIC -o libcheckserial_bp.so ./*.c -lm
```

## Conventions

- **Two sweep translation units.** `ladder_sweep.c` and `ladder_sweep_patched.c` share
  every statement except the patch hooks, and compile apart so the hooks cannot change
  how `-ffast-math` optimizes the plain sweep. Keep their shared statements in step.
- **Shared with CUDA.** The CUDA kernels in
  [`../../gpu/kernels/`](../../gpu/kernels/README.md) include `ladder_rules.h` and
  `patch.h` as device code, so the message rules and patch arithmetic are one text for
  both backends.
- **Mechanism space.** The sweeps work in the shot's trimmed mechanism space
  (`n_P + n_active_loss` columns). They read the extrinsic `clip(llr - prior)`, clipped
  at the sweep's own `LLR_MAX`, not the posterior.
- **Constants.** The kernel's compile-time constants (`MAX_DEG`, `MAX_ANC_ATOMS`, ...)
  are repeated in Python (`../../contract.py`, `../../loss/correlation.py`); a test
  checks that they agree.
