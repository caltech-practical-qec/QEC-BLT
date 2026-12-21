# `scripts/fpga_estimates`

The area and latency estimates of the paper's appendix "FPGA Compatibility" (its
subsections "Device Area" and "Latency", and the FPGA timing figure), counted in LUTs
and clock cycles on the decoder's own factor graph and configuration, and the sub-layer
order test behind one statement of "Device Area". Nothing is synthesized: each script's
docstring states its counting rule.

## Data Flow

The estimates, counted on the body window's factor graph:

```
                             +----------------------+      +---------------+
                             | window.py            | ---> | read_times.py |
                             | body window graph    |      +---------------+
                             +----------------------+
                                        |
                                        v
                             +----------------------+
                             | graph_counts.py      |
                             | sweep_units.py       |
                             | engines.py           |
                             +----------------------+
                                        |
                                        v
+---------------------+      +----------------------+
| reference_design.py | ---> | area.py              |
| published matrix    |      | LUTs of one pass     |
+---------------------+      +----------------------+
```

- `report.py` runs each part and writes `out/<part>.txt`.
- `reference_design.py` reads the decoding matrix published with Relay-BP.

The sub-layer order test, on the shots of the prior-mismatch study:

```
               +-------------------------+
               | prior-mismatch shots    |
               +-------------------------+
                            |
            +---------------+---------------+
            |                               |
            v                               v
+------------------------+      +------------------------+
| order_decode.py        |      | order_slices.py        |
| one order_variant arm  |      | arm D's sub-layers     |
+------------------------+      +------------------------+
            |  one record per block         |
            v                               v
+------------------------+      +------------------------+
| order_score.py         |      | out/order_slices.txt   |
+------------------------+      +------------------------+
            |
            v
+------------------------+
| out/order_test*.json   |
+------------------------+
            |  order_tables.py
            v
+------------------------+
| out/order_test*.md     |
+------------------------+
```

- `order_decode.py` decodes one of the four arms of `order_variant.py` on a GPU.

## Files

| File | Contents |
|---|---|
| `__init__.py` | Package docstring. |
| `window.py` | The body window and its factor graph at the paper's rates |
| `graph_counts.py` | Checks, variables, edges, inputs a check; the shared check logic |
| `sweep_units.py` | Compare-select units and tables of the loss sweep, by message rule |
| `engines.py` | Live ladders and the sweep engines a group needs |
| `area.py` | LUTs of one pass from the counts and four prices |
| `read_times.py` | Cycles of an iteration and the time of each read point |
| `reference_design.py` | Edges and check inputs of the reference design's graph |
| `report.py` | CLI: run every estimate and write `out/` |
| `failure_counts.json` | The failure counts the engines are sized against, with sources |
| `order_variant.py` | The four arms of the sub-layer order test: one pass in each order |
| `order_shots.py` | The test's shots and its decode records |
| `order_decode.py` | CLI: decode blocks with one arm on one GPU; resumes |
| `order_score.py` | CLI: accepts and wrong accepts by read, each arm paired with arm A |
| `order_tables.py` | CLI: `order_score`'s JSON as Markdown |
| `order_slices.py` | CLI: what arm D's sub-layers hold, from the circuits |
| `out/` | Committed outputs of all of the above |

## Results of the sub-layer order test

Against redrawing the partition (B), the shipped scheme (A) has 0.62 points more shots
accepted by the read at 80 iterations (0.165 ms) and 0.16 by the read at 480
(0.991 ms), both significant; wrong accepts 508 against 459 (redraw's ratio 0.90, 0.81
to 1.01); a fixed order 17.4 and 2.85 points fewer; time slices of half a round 50.8
and 52.0 fewer.

In detail, over the 296,000 shots A has 0.62 points more by the 80 read (0.165 ms:
38,120 shots only A had accepted by then, 36,281 only B, p = 1.6e-11) and 0.16 points
more by the 480 read (0.991 ms, p = 0.0002), with no significant difference in wrong
accepts (A 508, B 459; B's ratio 0.90, 0.81 to 1.01, p = 0.09). It accepts far more
than a fixed order (C: 17.4 and 2.85 points fewer by the two reads, the same wrong
accepts, 519) and than time slices (D, on 48,000 shots: 50.8 and 52.0 points fewer;
D's 10 wrong accepts against A's 170 are of the few shots it accepts, and it leaves
8,474 unaccepted by the last read against A's 599). `out/order_test.md` (A, B, C) and
`out/order_test_first32.md` (all four arms) give every rate.

## Conventions

The counting scripts take the paper's p. The order test's files and flags use the
stored rate of the prior-mismatch shots, half the paper's p.

## Usage

The estimates need the editable install of QEC-Atom (`pip install -e QEC-Atom`) and no
GPU; `reference_design` downloads one file at a pinned commit and checks its SHA-256:

```
CUDA_VISIBLE_DEVICES= python -m scripts.fpga_estimates.report [name ...]
```

The order test reads the prior-mismatch study's blocks
([`scripts/prior_mismatch/README.md`](../prior_mismatch/README.md))
and writes records to a directory of its own. Decode every rate and memory with arms A,
B and C, and the first 32 blocks of each point with arm D (`--blocks 32`), then score:

```
S=<prior-mismatch run directory>; R=<records directory>
python -m scripts.fpga_estimates.order_decode --shots $S --records $R \
    --arm A --basis Z --per 0.0025 --gpu 0
python -m scripts.fpga_estimates.order_score --shots $S --records $R --arms A B C \
    --out scripts/fpga_estimates/out/order_test.json
python -m scripts.fpga_estimates.order_score --shots $S --records $R --first 32 \
    --out scripts/fpga_estimates/out/order_test_first32.json
python -m scripts.fpga_estimates.order_slices --shots $S
```
