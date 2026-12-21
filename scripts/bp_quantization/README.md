# `scripts/bp_quantization`

The fixed-point study of the loss-aware Relay-BP decoder: the same shots are decoded
once in floating point and once with the BP decoder's values on a fixed-point grid, and
the failures are compared shot by shot. It feeds the figure and the text of the paper's
appendix "Quantization", under "FPGA Compatibility".

## Data Flow

Panels (c, d), BP8+ML on the shots of the prior-mismatch study:

```
+----------------------------------------+
| prior-mismatch run directory           |
| blocks of 250 shots, ML answers        |
+----------------------------------------+
                    |
                    v
+----------------------------------------+
| decode.py                              |
| float config or fixed-point twin       |
+----------------------------------------+
                    |  one record per block
                    v
+----------------------------------------+
| score.py                               |
| each arm paired with the float decode  |
+----------------------------------------+
                    |
                    v
+----------------------------------------+      +----------------------+
| data/*.json                            | ---> | tables.py (Markdown) |
+----------------------------------------+      +----------------------+
                    |
                    v
+----------------------------------------+
| quantization figure (c, d)             |
+----------------------------------------+
```

- `decode.py` builds its decoder with `variant.cascade` and writes
  `<point>/knob_<label>/arm_A/block_*.npz`.
- `score.py` puts the ML decoder's recorded answer behind both decodes.

Panels (a, b), BLT-*n* with every Relay-BP stage in 5-bit fixed point:

```
+----------------------------------------+
| conf/cascade/*.yaml                    |
| (paper_eval.fixed_alg_stage)           |
+----------------------------------------+
                    |  deploy.main job=eval, job.reuse=true
                    v
+----------------------------------------+
| BLT-n runs in 5-bit fixed point        |
| full shots of the evaluation           |
+----------------------------------------+
                    |  paired with float BLT-n
                    v
+----------------------------------------+
| quantization figure (a, b)             |
+----------------------------------------+
```

## Files

| File | Contents |
|---|---|
| `__init__.py` | Package docstring. |
| `shots.py` | The shots' layout in the prior-mismatch run directory, and the decode records |
| `variant.py` | The study's decoder: the shipped config, or each stage as its fixed-point twin |
| `decode.py` | CLI: decode blocks with one decoder on one GPU; resumes |
| `score.py` | CLI: pair arms with the float decode: failures, exact test, paired ratio, accepts by read |
| `tables.py` | CLI: `score`'s JSON as Markdown tables |
| `paper_eval.py` | Deploy builder of one Relay-BP stage in fixed point, for the BLT-*n* cascades |
| `conf/cascade/` | The BLT-*n* cascades with every Relay-BP stage in 5-bit fixed point |
| `data/` | `score` outputs, with each arm's format: the choice of steps (`tuning*.json`), the results (`results*.json`) |

## Conventions

- **Rates.** Files and flags use the stored rate `per` (Pauli and loss each at `per`);
  the paper's p is `2 per`. A row key `"<per> <basis>"` is one memory, `"<per>"` pools
  X and Z, and `"all"` pools every rate, weighted by each rate's shots.
- **Formats.** A `b`-bit message word has `2^(b-1) - 1` levels of step Δ on each side
  of zero; the posterior word is 4 bits wider on the same step. The `_quant` stage
  kinds round the message path only; the `_fixed` kinds also put the loss sweep on its
  own word (max* with a correction table) and the memory strengths on a grid. An arm
  label `fx<b>_s<step>` is `b`-bit messages with a sweep of that step.
- **Failure.** A shot fails when BP accepts a wrong correction, or when no read accepts
  it and the ML decoder's recorded answer is wrong.
- **Tuning blocks.** The steps, the sweep and the strengths' grid were chosen on the
  first blocks of each memory at one rate (`score.TUNING`) and frozen before any other
  block was decoded; the results leave those blocks out (`--skip-tuning`).

## Usage

The shots are the prior-mismatch study's
([`scripts/prior_mismatch/README.md`](../prior_mismatch/README.md)), drawn with
`SEEDING=shared` by `scripts/prior_mismatch/prep_points.sh` and answered by the ML
decoder through `oracle_arms ml`.
From the repository root, for each rate and memory:

```
S=<prior-mismatch run directory>
python -m scripts.bp_quantization.decode --shots $S --label float_m --basis Z --per 0.0025 --gpu 0
python -m scripts.bp_quantization.decode --shots $S --label fx5_s0p5 --bits 5 --step 0.75 \
    --sweep-bits 6 --sweep-step 0.5 --sweep-table -1 --strength-step 0.0625 \
    --basis Z --per 0.0025 --gpu 0
python -m scripts.bp_quantization.score --shots $S --float float_m \
    --arms fx8_s0p5 fx6_s0p5 fx5_s0p5 fx4_s0p5 --skip-tuning \
    --out scripts/bp_quantization/data/results_full_fixed.json
python -m scripts.bp_quantization.tables scripts/bp_quantization/data/results_full_fixed.json
```

Panels (a, b) are `deploy.main` eval runs beside each dataset's finished float runs:

```
python -m deploy.main job=eval data=<data config> \
    cascade=ml5_relay1ms_fixed5_ml_full_shot_lossy job.reuse=true \
    "hydra.searchpath=[file://$PWD/scripts/bp_quantization/conf]"
```
