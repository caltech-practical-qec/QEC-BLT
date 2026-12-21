# `src/ml_decoder/models`

The model architectures, their tokenizers and the window decoder's imprint OSD. Module
paths and state-dict keys match the checkpoints, which load strictly.

## Files

| File | Contents |
|---|---|
| `__init__.py` | Package docstring. |
| `attn_lp_decoder/` | The full-shot model and the transformer block of every model. |
| `attn_lp_decoder/__init__.py` | Package docstring. |
| `attn_lp_decoder/decoder.py` | `AttnLPDecoder`: input projection, transformer blocks, observable head. |
| `attn_lp_decoder/transformer_block.py` | `TransformerBlock`: pre-norm GroupRoPE attention with optional gate, then FFN. |
| `window_lp_decoder/` | The window models: imprint and observable model, joint model. |
| `window_lp_decoder/__init__.py` | Package docstring. |
| `window_lp_decoder/decoder.py` | `WindowLPDecoder` (imprint model then observable model), `SubModel`, imprint head layout. |
| `window_lp_decoder/joint.py` | `JointWindowLPDecoder`: one model with both heads. |
| `window_lp_decoder/backbone.py` | `BlockStack`: the transformer blocks of one model. |
| `window_lp_decoder/obs_inputs.py` | `obs_columns`: the feature columns the observable model reads. |
| `common/` | Code and memory layout, tokenizers, feature gather, GroupRoPE, irreps, imprint OSD. |
| `common/__init__.py` | Package docstring. |
| `common/token_maps.py` | `TokenMaps`: the token axis `[X checks, Z checks, observables]`. |
| `common/record_tables.py` | A full-shot context's detector, ancilla and readout tables in model index space. |
| `common/support_maps.py` | Support positions of each check, aligned across a check orbit. |
| `common/feature_layout.py` | `DynLayout`: column arithmetic of the full-shot feature segments. |
| `common/tokenizer.py` | `LPTokenizer`: the full-shot feature layout and gather index. |
| `common/features.py` | `SourceLayout`, `scatter_index`, `FeatureGather`: features as one gather of a shot's bits. |
| `common/feed_forward.py` | `FFN`, `SwiGLUFFN`, `build_ffn`. |
| `common/irreps.py` | `load_irreps`: the sorted unitary irreps of the code's group from its group dump. |
| `common/slot_plan.py` | Rotation-slot plan of a head for GroupRoPE. |
| `common/rot_tables.py` | Per-element rotation tables of one slot. |
| `common/group_rope.py` | `GroupRoPE`: rotation of q and k by each token's group element. |
| `common/lp_structure/__init__.py` | Package docstring. |
| `common/lp_structure/code_layout.py` | `LPArrays`, `load_lp_arrays`, `LPCodeView`. |
| `common/lp_structure/memory_layout.py` | `MemoryLayout`: qubits and rounds of a memory circuit. |
| `common/window/__init__.py` | Package docstring. |
| `common/window/tokenizer.py` | `WindowLPTokenizer`: features, live imprint rounds and metachecks of a body window. |
| `common/window/unit_measurements.py` | `UnitMeasurements`: the measurement map of one body unit. |
| `common/window/metacheck.py` | Lightest spanning metachecks and their basis on the imprint. |
| `common/window/imprint_repair.py` | `ImprintRepair`: metacheck parity and repair of the next imprint. |
| `common/window/imprint_osd_device.py` | `DeviceOsdCs`: OSD-CS as fixed tensor operations. |

## Conventions

- Check tokens lead the token axis (X checks, then Z checks, in check-matrix row
  order); one observable token per logical follows. Every group-indexed array is in
  the code's physical element order, with Cayley table `table[g, h] = index(g h)`.
- A window is `commit_units + buffer_units` body units; arrays over a window are
  unit-major, then round-major within a unit. The imprint covers `window_span` units
  after the commit region.
- Buffers derived from the tokenizer are non-persistent; the state dict is the
  checkpoint's weights plus the persistent GroupRoPE tables.
