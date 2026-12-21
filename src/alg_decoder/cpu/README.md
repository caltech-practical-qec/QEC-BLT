# `src/alg_decoder/cpu`

The CPU implementation of the algorithmic decoder's BP stages. Each CPU stage of a
cascade runs one **strategy**, progressively heavier BP on one shot at a time over the
check-serial min-sum C kernel in [`kernels/`](kernels/README.md). The first strategy
that accepts a shot decodes it; a shot no strategy accepts goes to the IP, or fails.

## Data Flow

```
              +----------------------------------+
              | stage.py: CpuStage               |
              | thread pool over shots           |
              +----------------------------------+
                               |  run_block
                               v
              +----------------------------------+
              | engine.py: CpuEngine             |
              | kernel state, LossPolicy         |
              +----------------------------------+
                               |  strategy.run
                               v
single legs   +----------------------------------+
  +---------- | strategies.py                    |
  |           | P0Sweep .. P4RelayTable          |
  |           +----------------------------------+
  |                            |  relays
  |                            v
  |           +----------------------------------+
  |           | relay.py                         |
  |           | remix and mem relays, CosetTally |
  |           +----------------------------------+
  |                            |
  |                            v
  |           +----------------------------------+      +---------------------+
  +---------> | bp.py                            | ---> | views.py            |
              | BP legs, LegContext              |      | per-shot graph view |
              +----------------------------------+      +---------------------+
                               |
                               v
              +----------------------------------+
              | kernels/                         |
              | libcheckserial_bp.so via ctypes  |
              +----------------------------------+
```

- `run_block(strategy, shot, ShotCarry)` runs one strategy on one shot, and
  `strategy.run(engine, shot)` calls the engine's relays or single BP legs: P0 and P3
  run single legs; P1, P2 and P4 run relays.

## Files

| File | Contents |
|---|---|
| `__init__.py` | Package docstring. |
| `stage.py` | `CpuStage` (one strategy as a batch stage) and `ShotCarry` (a shot's state between CPU stages) |
| `engine.py` | `CpuEngine` (runs one strategy on one shot), `LossPolicy`, `shot_key` |
| `strategies.py` | The five strategies P0 to P4, `ShotState`, `MemRelay` |
| `relay.py` | `RelayMixin`: the remix and mem relays and their acceptance; `CosetTally` |
| `bp.py` | `BPLegsMixin`: the single BP legs and kernel calls; `LegContext` |
| `views.py` | A shot's graph view with its frozen loss mechanisms removed |
| [`kernels/`](kernels/README.md) | The C kernel and its ctypes binding |

## Strategies

| Strategy | Stage kind | Runs on a shot |
|---|---|---|
| P0 | `cpu_sweep` | single BP legs over prior-scale and noise variants |
| P1 | `cpu_prior_relay` | a remix relay per prior scale |
| P2 | `cpu_quorum_relay` | a relay ensemble (remix or mem) with coset-quorum acceptance |
| P3 | `cpu_single_sweep` | single-leg variants, several seeds for the noisy ones |
| P4 | `cpu_relay_table` | a table of remix relay variants with noisy base priors |

`../stages/cpu.py` declares the stage kinds; the settings come from the configs in
`../configs/`.

## Conventions

- **Seeds.** Every leg's seed derives from the shot's detector values (`shot_key`), so
  a shot decodes identically in any batch, unless a wall budget is set.
- **Loss.** The decoder's blend fixes the `LossPolicy`. At blend 0 the legs use static
  loss priors on the shot's graph with its frozen loss mechanisms removed; above 0 they
  run the ladder sweep inside the C kernel, as the GPU stages do (the mem relay of a
  `cpu_quorum_relay` stage only with `mem_ladder`).
- **Shot state.** A shot carries its seed key, the best posterior of the legs that did
  not accept (the IP's warm start), its work tally and its BP time from one CPU stage to
  the next in a `ShotCarry`.
