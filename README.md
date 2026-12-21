# QEC-BLT

The decoders and the evaluation code of the paper *Practical Quantum Error Correction
Decoding with Neutral-Atom Loss*. The paper's decoder, BLT (Belief propagation Layered
between Transformer), is an algorithmic-neural decoder stack with three stages: an ML
pre-filter, loss-aware belief propagation run as an ensemble of Relay-BP passes, and an
ML fallback. It decodes memory experiments of the gross [[144,12,12]] code with atom
loss, as full shots or as streams in sliding windows. The circuits, the noise model
and the sampled datasets come from the QEC-Atom submodule.

## Overview

```
+----------------------------------------+
| QEC-Atom                               |
| memory circuit with atom loss, sampler |
+----------------------------------------+
                    |  deploy job=datagen
                    v
+----------------------------------------+
| LMDB dataset                           |
| full shots or streams                  |
+----------------------------------------+
                    |  deploy job=eval
                    v
+----------------------------------------+  confident
| ML pre-filter             (ml_decoder) | --------------------+
+----------------------------------------+                     |
                    |  not confident                           |
                    v                                          |
+----------------------------------------+  accepted           |
| Loss-aware BP            (alg_decoder) | --------------------+
+----------------------------------------+                     |
                    |  no answer within the latency budget     |
                    v                                          v
+----------------------------------------+  always        +----------+
| ML fallback               (ml_decoder) | -------------> |  accept  |
+----------------------------------------+                +----------+
                                                               |
                                                               v
+--------------------------------------------------------------------+
| reduce (decoder_eval): LER per round, acceptance per stage         |
+--------------------------------------------------------------------+
```

- The dataset holds the detectors, loss flags and observables of each shot. In
  `job=eval`, `decoder_eval` passes each full shot, or each body window of a stream,
  through the three stages.
- Loss-aware BP: nine Relay-BP passes on the loss-aware factor graph, with a vote at
  the read points.
- accept: the logical flips; a window also hands its imprint to the next window.
- reduce: LER per round with Wilson intervals, and the acceptance of each stage.

The prologue and epilogue windows of a stream, which the ML decoder does not decode, go
through the BP decoder and then a CPU fallback that ends in an integer program
(BP+IP).

## Repository layout

| Directory | Contents |
|---|---|
| [`src/alg_decoder`](src/alg_decoder/README.md) | The loss-aware BP decoder: GPU and CPU stages, the integer program, cascades of stages, DEM tools |
| [`src/ml_decoder`](src/ml_decoder/README.md) | Inference of the trained full-shot and window transformer decoders |
| [`src/decoder_eval`](src/decoder_eval/README.md) | Decoder protocols, dataset reading, the cascade over full shots or streams, result reduction |
| [`deploy`](deploy/README.md) | The Hydra entry point: dataset generation, evaluation and latency jobs, run locally or on Modal |
| [`scripts`](scripts/README.md) | Launch scripts of the paper's evaluation and the studies behind its other figures and tables |
| [`tests`](tests/README.md) | The test suite |
| `checkpoints` | The released ML weights (fetched, below), their checksums, and the readout gauge fixings |
| [`QEC-Atom`](QEC-Atom/README.md) | Submodule: codes, circuits, atom-loss noise, samplers, datasets |

## Installation

- Linux on x86-64, conda, gcc and g++ (C++17), and `curl` for the checkpoints.
- An NVIDIA GPU for any decode through `deploy`: every shipped cascade has GPU stages.
  The driver must support CUDA 13.0 (torch's `cu130` wheels). Without a GPU, dataset
  generation, the CPU stages and the CPU tests run.
- CUDA 12's cuBLAS for `cupy-cuda12x`: a CUDA 12 toolkit on the host, or cupy's `ctk`
  extra. Beside torch's CUDA 13 wheels, cupy finds it only in a process that has
  imported torch, so import torch first when using `alg_decoder` on its own.

```bash
git clone --recurse-submodules https://github.com/caltech-practical-qec/QEC-BLT.git && cd QEC-BLT
conda create -n qec-blt -c conda-forge python=3.11
conda activate qec-blt
pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cu130
pip install ./QEC-Atom                  # builds its Cython extensions
pip install ".[cupy,ml,deploy]"         # compiles the CPU kernel
```

A GitHub ZIP download holds neither the submodule nor the weights. Run every command
from the root of the clone: the configs name `checkpoints/`, the code files and group
dumps under `QEC-Atom/data/`, the datasets (`data/precomputed/`, or
`$DECODE_DATA_ROOT`) and the DEM map cache (`data/dem_maps/`, or `$QEC_DEM_CACHE`) by
paths relative to it. The IP stage, which ends the boundary windows of every window
cascade, needs the `gurobi` extra and a Gurobi license.

**Development.** Replace the last two `pip install` lines with editable installs, then
build the CPU kernel in place. The tests and the studies under `scripts/` need these
editable installs. Rebuild the kernel after any change to its `.c` files: a stale build
decodes differently without an error.

```bash
pip install -e QEC-Atom
pip install -e ".[cupy,ml,deploy,dev,gurobi]"
( cd src/alg_decoder/cpu/kernels && \
  gcc -O3 -ffast-math -march=native -shared -fPIC -o libcheckserial_bp.so ./*.c -lm )
pre-commit install
```

### Exact environment of the paper's runs

The install above pins only torch. The paper's runs used the Modal image of
`deploy/modal_app.py`: Python 3.11, then

```bash
pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cu130
pip install "cupy-cuda12x[ctk]==14.1.1" Cython==3.2.4 numpy==2.2.6 scipy==1.17.1 \
    stim==1.16.0 hydra-core==1.3.2 omegaconf==2.3.0 psutil==7.2.2 tqdm==4.67.3 \
    lmdb==2.2.0 gurobipy==13.0.2
```

with QEC-Atom installed from the submodule and the CPU kernel built by

```bash
gcc -O3 -ffast-math -march=x86-64-v3 -shared -fPIC -o libcheckserial_bp.so ./*.c -lm
```

(`x86-64-v3`, AVX2 and FMA, because the machine that builds the image is not the one
that runs it). A build with `-march=native` can differ in the last bits of a posterior,
which can flip a shot near a decision boundary: counts agree within binomial spread,
single shots need not.

## Checkpoints

The ML weights are files of the repository's GitHub release `v0.1.0`, and
`checkpoints/SHA256SUMS` lists them with their SHA-256. The release holds the lossy
models: the full-shot and window decoders of the X and Z memories, and the joint window
decoder of the ablation. The configs of the lossless models in `src/ml_decoder/configs/`
have no released weights. From the root of the clone, fetch and verify:

```bash
while read -r _ file; do
  curl -L --fail --create-dirs -o "checkpoints/$file" \
    "https://github.com/caltech-practical-qec/QEC-BLT/releases/download/v0.1.0/${file##*/}"
done < checkpoints/SHA256SUMS
( cd checkpoints && sha256sum -c SHA256SUMS )
```

The readout gauge fixings (`checkpoints/*.npz`) are in the repository.

## Quick start

**Without a GPU.** Sample 64 full shots of the 12-round lossy gross-code memory, then
decode them with the CPU stages of the BP decoder in place of the cascade's GPU and ML
entries:

```bash
python -m deploy.main job=datagen data=gross144_onebit4_r12_dep2e-3_lossy_Z \
    data.num_shots=64 data.path=gross_144_12_12/memZ_r12_onebit4_dep_2e-3_loss_2e-3_64 job.num_workers=1
python -m deploy.main job=eval data=gross144_onebit4_r12_dep2e-3_lossy_Z \
    data.num_shots=64 data.path=gross_144_12_12/memZ_r12_onebit4_dep_2e-3_loss_2e-3_64 \
    cascade=bp_relay8ms_ml_full_shot_lossy device.budget=false hydra.run.dir=runs/first-example \
    'cascade.entries=[{_target_: deploy.build.alg_stages, config: loss_reliable_first_2026_11, stages: [BP_P0, BP_P1, BP_P2, BP_P3, BP_P4], batch_size: 64}]'
```

`runs/first-example/summary.json` then holds the LER and the shots each stage accepted.

**With a GPU.** Decode the same shots with BLT-1, the full-shot cascade of the paper
(needs the checkpoints):

```bash
python -m deploy.main job=eval data=gross144_onebit4_r12_dep2e-3_lossy_Z \
    data.num_shots=64 data.path=gross_144_12_12/memZ_r12_onebit4_dep_2e-3_loss_2e-3_64 \
    cascade=ml5_relay1ms_ml_full_shot_lossy
```

The other jobs, config groups and the Modal launcher are in
[`deploy/README.md`](deploy/README.md).

## Reproducing the paper

The cascades map to the paper's decoders as follows: `ml5_relay<n>ms_ml_*` is BLT-*n*,
`bp_relay<n>ms_ml_*` is BP*n*+ML, and `ml_only_*` is the ML-only decoder. The studies
under `scripts/` commit their result tables beside their code.

| Paper item | Produced by | See |
|---|---|---|
| LER/round of the gross-code memory, full shots and streams | `scripts/launch_gross144_lossy_full_shot.sh`, `scripts/launch_gross144_lossy_streams.sh` | [`scripts/README.md`](scripts/README.md) |
| Breakdown of BLT by stage | the full-shot launch, then `scripts/show_acceptance.py` | [`scripts/README.md`](scripts/README.md) |
| Evaluation datasets | the data configs in `deploy/conf/data/`, sampled by the launch scripts | [`deploy/README.md`](deploy/README.md) |
| Decoding throughput on full shots | the runs of the full-shot launch | [`scripts/README.md`](scripts/README.md) |
| Latency of the ML decoder per body window | `python -m deploy.main job=latency` | [`deploy/README.md`](deploy/README.md) |
| Ablations of the window decoder (in part, below) | `scripts/launch_gross144_lossy_streams.sh` | [`scripts/README.md`](scripts/README.md) |
| Plain BP on the loss-unaware DEM, the prior-averaged DEM and the loss-aware factor graph: convergence, LER among converged shots, schedules | `job=bp_comparison`, `scripts/bp-comparison/` | [`scripts/bp-comparison/README.md`](scripts/bp-comparison/README.md) |
| Relay-BP on the prior-averaged DEM and the loss-aware factor graph: figures, comparison tables, parameter table | `scripts/bp-comparison/` | [`scripts/bp-comparison/README.md`](scripts/bp-comparison/README.md) |
| Accuracy of the linear approximation: the prior-mismatch figure, and in the appendix of the same name the figure of reachable vectors against atoms lost | `scripts/prior_mismatch/` | [`scripts/prior_mismatch/README.md`](scripts/prior_mismatch/README.md) |
| Decoder failures by shot weight | `scripts/shot_weight/` | [`scripts/shot_weight/README.md`](scripts/shot_weight/README.md) |
| Relay-BP with fixed-point messages, in BP8+ML and in BLT-*n* | `scripts/bp_quantization/` | [`scripts/bp_quantization/README.md`](scripts/bp_quantization/README.md) |
| FPGA area and timing of the BP decoder | `scripts/fpga_estimates/`, `alg_decoder.schedule_cost` | [`scripts/fpga_estimates/README.md`](scripts/fpga_estimates/README.md) |
| Degenerate mechanisms and inexact averages in factor graphs of logical circuits | `scripts/logic-factor-graphs/` (the circuits of other works are not included) | [`scripts/logic-factor-graphs/README.md`](scripts/logic-factor-graphs/README.md) |
| Configurations of the networks | `src/ml_decoder/configs/` | [`src/ml_decoder/README.md`](src/ml_decoder/README.md) |

Not released at the moment, available upon request from the authors (they need the ML
training code or further models):

- the LER of 40-round streams with trained boundary models (the boundary models);
- the window decoder's response to injected imprint differences;
- in the window decoder ablations, the variant without the greedy kernel search (its
  model) and the joint model's rate on 100-round streams; the stream launch decodes the
  full decoder, the variant without imprint OSD and the joint model on the streams of
  10^5 rounds;
- the distribution of the minimum weight w(d) without atom loss, the training
  hyperparameters and the greedy kernel search table (training code).

## Tests

From the root of the clone; details in [`tests/README.md`](tests/README.md). Tests that
need a checkpoint skip without it, except the two slow tests of
`tests/deploy/test_deploy_real_decoders.py`.

```bash
CUDA_VISIBLE_DEVICES="" python -m pytest tests -m "not slow and not gpu"   # CPU only
CUDA_VISIBLE_DEVICES=<card> python -m pytest tests -m "not slow"           # default, one GPU
CUDA_VISIBLE_DEVICES=<card> python -m pytest tests                         # full, with slow tests
```

## Citing

The paper this code accompanies: Ryan Liu, Zachary Mann, Lucas Tecot, Muzhou Ma,
Cho-Jui Hsieh, Hsin-Yuan Huang and Aditya Bhardwaj, *Practical Quantum Error Correction
Decoding with Neutral-Atom Loss*,
[arXiv:2612.30843](https://arxiv.org/abs/2612.30843) (2026).

```bibtex
@article{liu2026practical,
  title   = {Practical Quantum Error Correction Decoding with Neutral-Atom Loss},
  author  = {Liu, Ryan and Mann, Zachary and Tecot, Lucas and Ma, Muzhou and Hsieh, Cho-Jui and Huang, Hsin-Yuan and Bhardwaj, Aditya},
  journal = {arXiv preprint arXiv:2612.30843},
  year    = {2026},
}
```

The authors of this code are the authors of the paper. Ryan Liu, Zachary Mann and
Lucas Tecot contributed equally. Contact: Ryan Liu (ryanliu@caltech.edu), Zachary Mann
(zmann@caltech.edu), Lucas Tecot (lucasmtecot@ucla.edu). The ML training code is
available from Ryan Liu on request.

## License

For academic and other non-commercial use only: the license is in `LICENSE`. Copyright
2026 California Institute of Technology and the Regents of the University of California.
The submodule `QEC-Atom/` is a separate repository under the same license.
