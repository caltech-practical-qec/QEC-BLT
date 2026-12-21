# `scripts/shot_weight`

The study behind the paper's appendix "Decoder Performance by Shot Weight" and its
figure of decoder failures by combined weight. It decodes the same shots with the
shipped BP cascade and the full-shot ML decoder and reads both against the
shot's weight w(d), the fewest Pauli error mechanisms that explain its
detectors given its lost atoms, on the gross code's 12-round memory with
one-bit teleportation and atom loss.

## Data Flow

```
                         +---------------------------------------------+
                         | linear approximation DEM (loss_model.py)    |
                         +---------------------------------------------+
                                                |  sample.py
                                                v
                         +---------------------------------------------+
                         | runs/shot_weight_loss/shots/*.npz           |
                         +---------------------------------------------+
                                                |  decode_shards.py (bp, ml)
                                                v
                         +---------------------------------------------+
                         | runs/shot_weight_loss/records/{bp,ml}/*.npz |
                         +---------------------------------------------+
                                                |  figures.py --loss
                                                v
+-----------------+      +---------------------------------------------+
| anchor.py       | ---> | loss/data/*.json                            |
| anchor_table.py |      | loss_combined/data/*.json                   |
+-----------------+      +---------------------------------------------+
                                                |  text_numbers.py
                                                v
                         +---------------------------------------------+
                         | loss_combined/data/text_numbers.txt         |
                         +---------------------------------------------+
```

- `sample.py` draws the shots (`loss_model.py`), weighs them (`weight.py`,
  `loss_weight.py`) and bins them (`loss_design.py`).
- `decode_shards.py` writes one record per shard and decoder (`decode.py`, GPU).
- `figures.py --loss` writes `loss/data/`, and with `--atom-share 0.5`
  `loss_combined/data/`: bins, cuts, halves by atoms lost, price of a lost atom
  (`report.py`).
- `anchor.py` and `anchor_table.py` write `loss/data/anchor.json`: the model's shots
  against tableau shots.

## Files

| File | Contents |
|---|---|
| `__init__.py` | Package docstring: the study and its entry points. |
| `weight.py` | w(d) by a greedy search over the DEM's mechanisms; the Pauli-only design (bins, rates, rounds, stopping rule, intervals) |
| `loss_model.py` | shots with atom loss drawn from the linear approximation DEM, with their labels |
| `loss_weight.py` | w(d given losses): the greedy search modulo the gauge of the active loss locations |
| `loss_design.py` | the design with atom loss: bins of five weights, each at its own rate, rounds per bin |
| `store.py` | shards of labeled shots and decode records on disk |
| `decode.py` | the shipped cascade and the full-shot ML decoder on a shard |
| `report.py` | records reduced per bin and cut (ML alone, BP alone, BP+ML, BLT); combined weight; price of a lost atom |
| `sample.py` | CLI: draw shards (CPU) |
| `decode_shards.py` | CLI: decode shards with one decoder on one GPU; resumable, shardable across processes |
| `figures.py` | CLI: write the tables to `loss/data/` or `loss_combined/data/` |
| `tables.py` | the tables read back and checked against one another |
| `text_numbers.py` | CLI: the numbers behind the appendix text, from the committed tables |
| `anchor.py` | CLI: model shots at one point, decoded by both decoders (GPU) |
| `anchor_table.py` | CLI: model shots against the prior-mismatch study's tableau shots |
| `loss/data/` | tables by Pauli weight, the price of a lost atom, the anchor check (generated) |
| `loss_combined/data/` | tables by combined weight, shots by rate drawn, `text_numbers.txt` (generated) |

## Conventions

- **Combined weight.** The figure bins shots by w(d) + n_lost/2
  (`report.combined`). A combined bin takes the same rounds from every Pauli
  bin that feeds it, so it mixes two or three neighboring rates.
- **Cuts.** A stage receives nothing from the stages before it, so the one
  record of the whole cascade gives every cut: the cascade after k stages
  alone (a shot no stage accepts counts as a failure), with the ML decoder
  behind it (BP+ML), and with the ML pre-filter ahead of it (BLT).
- **Rates.** The paper's p is twice the study's: the study puts every Pauli and
  loss channel at p, the paper at p/2.
- **Pauli-only part.** `weight.py` and the commands without `--loss` run the
  memory without loss; its ML decode needs model weights that are not
  released, and no result of it is committed.
- Needs numba for the weight search. `weight.py` and `loss_model.py` find the
  code file through `qec_atom.__file__` (editable install of QEC-Atom).

## Usage

From the repository root (a GPU for the decodes):

```
for b in Z X; do
  python -m scripts.shot_weight.sample --loss --basis $b --bins 15 20 25 30 35 40 45 \
      --rounds 100000 --shard-rounds 400
  python -m scripts.shot_weight.sample --loss --basis $b --bins 50 55 60 \
      --rounds 20000 --shard-rounds 400
done
python -m scripts.shot_weight.decode_shards ml --loss --gpu 0 --basis Z X
python -m scripts.shot_weight.decode_shards bp --loss --gpu 0 --basis Z X
python -m scripts.shot_weight.figures --loss --basis Z X
python -m scripts.shot_weight.figures --loss --atom-share 0.5 --basis Z X
python -m scripts.shot_weight.text_numbers --out scripts/shot_weight/loss_combined/data/text_numbers.txt
```

A bin's sampler is seeded per bin and replayed from the start for a later range
of rounds, so a round does not depend on how the rounds were cut into shards.
The sampled bits are reproducible only on the same stim build.
