# `src/ml_decoder`

Inference for the paper's ML decoders of the gross code: transformer decoders with the
GroupRoPE positional encoding, as a full-shot decoder and a sliding-window decoder of
one body window. The models run beside `alg_decoder` on the same QEC-Atom contexts and
satisfy the protocols of `src/decoder_eval/protocol.py` structurally. The training
code is not part of this repository.

## Data Flow

Build, once per context, on the host:

```
          +----------------------------+      +----------------------------+
          | FullShotContext or         |      | code .npz                  |
          | WindowContext              |      | (config.code_path)         |
          +----------------------------+      +----------------------------+
                        |  MemoryLayout                     |  load_lp_arrays
                        +-----------------+-----------------+
                                          |
                                          v
                        +-----------------------------------+
                        | LPCodeView                        |
                        +-----------------------------------+
                                          |
                        +-----------------+-----------------+
                        |                                   |
                        v                                   v
          +----------------------------+      +----------------------------+
          | tokenizer                  |      | irreps of the group dump   |
          | TokenMaps, feature_index,  |      | <code dir>/../groups/      |
          | metachecks                 |      | (load_irreps)              |
          +----------------------------+      +----------------------------+
                        |                                   |
                        +-----------------+-----------------+
                                          |
                                          v
+----------------+      +-----------------------------------+
| checkpoint .pt | ---> | model                             |
+----------------+      +-----------------------------------+
```

- `runtime.load_weights` loads the checkpoint strictly, casts and fuses it.

Decode, per batch, on the device as one branch-free function:

```
+----------------------------------+
| det_values, det_dirty, meas_lost |
+----------------------------------+
                 |  upload
                 v
+----------------------------------+  crossing (window)
| DeviceGaugeFixing (lossy models) | -----------------+
+----------------------------------+                  |
                 |                                    |
                 v                                    |
+----------------------------------+                  |
| FeatureGather                    |                  |
+----------------------------------+                  |
                 |                                    |
                 v                                    |
+----------------------------------+                  v
| full shot: AttnLPDecoder         |  imprint  +--------------+
| window: imprint model, then      | --------> | next imprint |
| observable model                 |           | XOR crossing |
+----------------------------------+           +--------------+
                 |  obs logits
                 v
+----------------------------------+
| logical flip, acceptance flag    |
+----------------------------------+
```

- A window's detector values arrive with the incoming imprint applied.
- Window: the imprint model's output is thresholded and repaired (`ImprintRepair`)
  before the observable model reads it.
- The results return to the host.

## Files

| File | Contents |
|---|---|
| `__init__.py` | Package docstring; nothing is re-exported. |
| `config.py` | `FullShotConfig`, `WindowConfig`, `JointWindowConfig`, `ModelSettings`, `RuntimeSettings`; strict JSON loading. |
| `full_shot.py` | `MLFullShotDecoder`: the full-shot decoder. |
| `window.py` | `MLWindowDecoder`: the window decoder of one body window, with a two-model or a joint config. |
| `gauge_fixing.py` | `ReadoutGaugeFixing` (a fixing file) and `DeviceGaugeFixing` (its application and the crossing on the device). |
| `graph_replay.py` | `GraphReplay`: a decode replayed as a CUDA graph captured per batch shape. |
| `runtime.py` | Weight loading, device residency, compile modes, acceptance flag, batch reading, autocast, clock. |
| `configs/` | One JSON per trained model. |
| [`models/`](models/README.md) | Architectures, tokenizers, feature gather, irreps, imprint OSD. |

## Configs and weights

`configs/` holds one JSON per trained model. `checkpoint` names its weights file,
`checkpoints/epoch100-ema/<run>.pt`; `code_path` names the code file under
`QEC-Atom/data/codes/`; `readout_gauge_fixing` names a fixing file
`checkpoints/readout_gauge_*.npz` (committed) for the lossy models and is null for the
lossless ones.

| File | Contents |
|---|---|
| `attn_lp_*_{lossless,lossy}_mem{X,Z}_large.json` | Full-shot decoder (`FullShotConfig`). |
| `window_lp_*_{lossless,lossy}_mem{X,Z}_large.json` | Window decoder (`WindowConfig`). |
| `window_lp_*_lossy_no_osd_mem{X,Z}_large.json` | The lossy window decoder without the imprint OSD; same weights. |
| `joint_window_lp_*_lossy_memZ_large.json` | Joint window decoder (`JointWindowConfig`), the conditioning ablation. |

The weights are downloaded separately; the root `README.md` explains how and
`checkpoints/SHA256SUMS` lists them. Weights for the lossless configs are not released.
A checkpoint holds `model_state_dict` and `fix_readout_gauge`, the setting the model was
trained at, which must match whether the config names a fixing.

## Conventions

- **Acceptance.** `accept_margin` (null or a number >= 0) accepts a row when its
  smallest `|observable logit|` reaches the margin; null accepts every row. The
  imprint logits do not enter, and a rejected row still holds the decoder's answer.
- **Device memory.** Constructors build everything on the host. `load()` moves the
  modules to `runtime.device` and builds the decode; `unload()` returns them to the
  host. `predict` loads on demand, outside its clock.
- **Compile modes.** `runtime.compile_mode` is null (eager), a `torch.compile` mode,
  or `"cuda-graph"` (`graph_replay`, CUDA only, one graph per batch size; pad to fixed
  sizes). A decode repeats bit for bit in one mode on one device; between modes, a
  logit at the margin or at 0 can be decided the other way.
- **Group dumps.** The irreps come from the QEC-Atom group dump in
  `<dir>/groups/` beside the code file `<dir>/codes/<name>.npz` whose multiplication
  table equals the code's Cayley table. A code over another group needs its dump built
  with QEC-Atom's GAP scripts first.
- **Readout gauge fixing.** A fixing file is specific to one circuit, memory basis and
  unit cut (or round count of a full shot), but not to a noise level.
  `scripts/export_readout_gauge.py` writes it and needs the training code.

## Usage

```python
from ml_decoder.config import WindowConfig
from ml_decoder.window import MLWindowDecoder

decoder = MLWindowDecoder(WindowConfig.from_json(path), window_context)
obs, next_imprint, accepted, seconds = decoder.predict(body_window)
decoder.unload()  # frees device memory; the next predict loads again
```

`body_window.imprint` is the previous window's `next_imprint`. `MLFullShotDecoder`
works the same way and returns `obs, accepted, seconds`. Run from the repository root:
the paths in a config are relative to the working directory.
