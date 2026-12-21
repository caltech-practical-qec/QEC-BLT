# `src/alg_decoder/stages`

The stage kinds a decoder cascade is built from, and the one build that turns a
config's stage list into runnable stages. A stage is one decoding algorithm (its
kind) with every knob stated; the decoder (`../decoder.py`, `escalate`) runs the
built stages in order. No stage calls another.

## Data Flow

```
                  +-------------------------------------+
                  | config.StageConfig                  |
                  | kind, name, label, knobs            |
                  +-------------------------------------+
                                     |
                                     v
                  +-------------------------------------+
                  | registry.KINDS[kind]                |
                  | StageKind.check                     |
                  +-------------------------------------+
                                     |
                                     v
                  +-------------------------------------+
                  | build.build_stages                  |
                  | StageKind.build                     |
                  +-------------------------------------+
                                     |
           +-------------------------+-------------------------+
           |                         |                         |
           v                         v                         v
+---------------------+   +---------------------+   +---------------------+
| GpuStage            |   | CpuStage            |   | IpStage             |
| (../gpu/stage.py)   |   | (../cpu/stage.py)   |   | (ip.py)             |
+---------------------+   +---------------------+   +---------------------+
```

- `StageKind.check(knobs, execution, blend_alpha)` validates a stage;
  `StageKind.build(ctx, stage, execution, blend_alpha, Place)` builds it.
- `GpuStage`: BP or Relay-BP, with wrappers. `CpuStage`: one shared `CpuEngine` per
  context and loss policy. `IpStage`: the Gurobi IP, always last.

## Files

| File | Contents |
|---|---|
| `__init__.py` | Package docstring. |
| `kind.py` | `StageKind` (what a kind declares: device, knob and execution types, check, build, `runs_ladder`, fixed label), `Place` (where a stage sits in the cascade) and `StageSpec` (a config's stage as the build reads it) |
| `registry.py` | `KINDS`, every kind by name, and the rules for stage names and accept labels |
| `build.py` | `build_stage`, `build_stages`: the one build of every cascade stage |
| `gpu.py` | GPU kinds: `gpu_bp`, `gpu_bp_split`, `gpu_relay` and the consensus-vote relay kinds, with their float, quantized-message and fixed-point variants |
| `cpu.py` | the five CPU strategies of `../cpu/strategies.py` as kinds |
| `ip.py` | the `ip` kind and `IpStage` |

## Conventions

- **Stage contract.** A stage takes a `ShotBatch` (the shots no earlier stage accepted)
  and returns a `StageOut` (both in `../protocol.py`): the shots it accepted with their
  results, and the batch it passes on. A GPU stage passes its rejects on wherever it
  sits. The last stage of a cascade, if it is a CPU stage, consumes every shot and marks
  failures with their best posterior as the IP's warm start. An `ip` stage consumes
  every shot. The cascade fails what no stage consumed.
- **Adding a kind.** Declare a `StageKind` with its knob and execution dataclasses,
  check and build, and list it in `registry.KINDS`. Other places name kinds:
  `../config.py` (an `ip` stage must be last), `build.build_stages` (the `gpu_bp` chunk
  scale and the CPU kinds), and the latency model `../schedule_cost.py`, which costs
  only the GPU kinds it lists. A new knob on an existing kind must also be written into
  every shipped config under `../configs/`.
