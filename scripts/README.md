# `scripts`

Launch scripts of the paper's evaluation and the studies behind its other figures and
tables. The evaluations run through `deploy/` (`python -m deploy.main`,
[`deploy/README.md`](../deploy/README.md)); the scripts here launch them or read their
results, and each subdirectory holds one study with its own code and committed results.

## Files

| File | Contents |
|---|---|
| `launch_gross144_lossy_full_shot.sh` | Launches the 12-round full-shot evaluation of the lossy gross [[144,12,12]] memory on Modal (phases `plan`, `data`, `eval`, `collect`). Paper: the LER/round figure (a, b), the breakdown of BLT by stage, the tables of evaluation datasets and full-shot throughput. |
| `launch_gross144_lossy_streams.sh` | Launches the stream (sliding-window) evaluation and the window-decoder ablations on Modal, same phases. Paper: the LER/round figure (c, d), the table of evaluation datasets, and in part the ablation table of the window decoder. |
| `launch_lib.sh` | Shared body of both launch scripts: knobs, dataset and container sizing, launch queue, phases. |
| `show_acceptance.py` | Per finished run, the windows or shots each cascade stage saw and accepted. Paper: the breakdown of BLT by stage. |
| `export_readout_gauge.py` | Exports the readout gauge fixing an ML checkpoint was trained with; needs the training code. |
| `run_slow_gates.sh` | Runs the tests marked `slow`, detached or with `--wait`. |
| [`bp-comparison/`](bp-comparison/README.md) | Plain BP and Relay-BP on the loss-unaware DEM, the prior-averaged DEM and the loss-aware factor graph. Paper: section "Impact of the Ladder on BP Performance" and appendix "Comparison of Factor Graphs on a Gross-code Memory". |
| [`logic-factor-graphs/`](logic-factor-graphs/README.md) | Degenerate mechanisms and inexact prior averages of the loss-aware factor graph of logical circuits. Paper: the table of appendix "Factor Graphs for Logical Circuits". |
| [`prior_mismatch/`](prior_mismatch/README.md) | The linear approximation DEM against the exact model of each shot's losses. Paper: section "Accuracy of the Linear Approximation" and its prior-mismatch figure, and the appendix of the same name with its figure of reachable vectors against atoms lost. |
| [`shot_weight/`](shot_weight/README.md) | The BP cascade against the full-shot ML decoder by shot weight. Paper: appendix "Decoder Performance by Shot Weight". |
| [`bp_quantization/`](bp_quantization/README.md) | Loss-aware Relay-BP with fixed-point messages against floating point. Paper: the figure of appendix "Quantization". |
| [`fpga_estimates/`](fpga_estimates/README.md) | The area and latency counts of the FPGA appendix, recomputed from the decoder's factor graph. Paper: appendices "Device Area" and "Latency", and the FPGA timing figure. |

## Usage

The launch scripts and `run_slow_gates.sh` run from the repository root. The launch
scripts read their settings from environment variables, listed in each script's header.

```
scripts/launch_gross144_lossy_full_shot.sh plan    # then data, eval, collect
python scripts/show_acceptance.py runs/production/<RUN_TAG>
```
