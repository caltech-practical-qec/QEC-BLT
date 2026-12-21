# `src/alg_decoder/gpu`

The GPU (cupy/CUDA) decoders of the algorithmic cascade: loss-aware BP and
Relay-BP, each running the ladder sweep ([`../loss/`](../loss/README.md)) inside every
iteration, and the stage that runs either one in a cascade. This directory owns
each decoder's device state and launches; the CUDA itself is in `kernels/`.

## Data Flow

```
                   +-------------------------------------+
                   | ../stages/gpu.py                    |
                   | knobs, build                        |
                   +-------------------------------------+
                                      |
                                      v
                   +-------------------------------------+
                   | stage.py: GpuStage                  |
                   | and its wrappers                    |
                   +-------------------------------------+
                                      |
           +--------------------------+--------------------------+
           |                          |                          |
           v                          v                          v
+----------------------+   +----------------------+   +----------------------+
| bp.py: GpuBP         |   | relay.py: GpuRelayBP |   | split.py: SplitTypes |
| bp_schedule.py       |   | relay_chunks.py      |   | a BP decoder per     |
| bp_graph.py          |   | relay_graph.py       |   | check type           |
+----------------------+   +----------------------+   +----------------------+
           |                          |                          |
           +--------------------------+--------------------------+
                                      |
                                      v
                   +-------------------------------------+
                   | kernels/                            |
                   | CUDA modules, graph tables, capture |
                   +-------------------------------------+
```

- Wrappers of `GpuStage`: `ScaledPrior`, `CostVeto`, `PauliJitter`, `SoftMerge`,
  `Consensus`, `LatchStops`.
- `bp_schedule.py` plans and `bp_graph.py` captures the CUDA graphs of `GpuBP`;
  `relay_chunks.py` (chunks, rebatch, entries) and `relay_graph.py` (capture) serve
  `GpuRelayBP`.
- `kernels/` also holds the ladder sweep.

## Files

| File | Contents |
|---|---|
| `__init__.py` | Package marker; importing needs no GPU. |
| `bp.py` | `GpuBP`: BP decoder tables, buffers and `run`. |
| `bp_graph.py` | `BPGraphs`: the CUDA graphs `GpuBP` captures per batch width, the latch, the early exit and the lane move. |
| `bp_schedule.py` | The BP iteration schedule as pure arithmetic: per-iteration launches, segment replay and exit pieces. |
| `relay.py` | `GpuRelayBP` and `RelayPhase`: the relay decoder. |
| `relay_graph.py` | `RelayGraphs`: a relay bundle's device buffers and its leg-0 and leg-N graphs. |
| `relay_chunks.py` | `run_phase`: Relay-BP over a call, in chunks, with live lanes repacked as shots reach their quorum. |
| `split.py` | `one_type_graph` and `SplitTypes`: decode each check type on its own graph, accept where the combined correction reproduces every detector. |
| `stage.py` | `GpuStage`, the cascade stage over a decoder, and the wrappers a stage's knobs put around it. |
| `kernels/` | CUDA sources, compiled modules, shared graph tables and capture: [`kernels/README.md`](kernels/README.md). |

## Conventions

- **Numbered notes.** Error messages of `GpuBP` cite "note 10" (early exit) and
  "note 12" (checkpoints), kept by number in `bp.py`'s module docstring.
- **Hard freeze.** Both decoders pin a mechanism whose prior is at or above
  `loss.masking.FROZEN_THR` (a loss mechanism the shot's measurements rule out)
  so no evidence can flip it, and clamp what the ladder writes to
  `LADDER_MAX_OUT`, below that threshold, so an active mechanism never reads as
  frozen.
- **Acceptance.** BP accepts a shot whose final (or, latched, first) hard
  decision reproduces its detector values. Relay-BP accepts once `quorum`
  converged legs agree on one logical coset. A `Consensus` of Relay-BP passes
  accepts where every pass agrees (`gpu_relay`), where `agree` passes do
  (`gpu_relay_agree`), or where the largest agreeing group has at least `agree`
  passes and is strictly largest (`gpu_relay_largest`, the paper's parallel-pass
  vote). Relay-BP's `quorum` is the paper's quorum acceptance.
- **Batch widths.** Graphs are captured per batch width. Both decoders pad calls
  to standing widths so a cascade's varying survivor counts reuse a few graphs;
  BP pads with copies of lane 0, Relay-BP with dummy shots frozen after leg 0.
  Padding never changes a shot's result.
- **Device priors.** `stage.device_priors` names the decoders that take a
  batch's priors as a cupy array (`GpuBP`, bare or under the full soft merge,
  and `SplitTypes` where both sides do); a window decoder whose every stage
  does keeps each batch's priors on the card.
