# `scripts/logic-factor-graphs`

Checks where the loss-aware factor graph of each circuit in a folder is not exact,
and writes the table of the paper's appendix "Factor Graphs for Logical Circuits".
Nothing is decoded.

## Data Flow

```
+----------------------------+      +----------------------------+
| qec_atom_circuits.py       |      | other works' circuits      |
| this repository's circuits |      | (Gidney, Bhardwaj, tqec)   |
+----------------------------+      +----------------------------+
              |                                   |
              +-----------------+-----------------+
                                |
                                v
              +-----------------------------------+
              | external-circuits/                |
              | <provenance>_circuits/*.stim      |
              +-----------------------------------+
                                |
                                v
              +-----------------------------------+
              | check_factor_graphs.py            |
              | --anti-commons                    |
              +-----------------------------------+
                                |
                                v
              +-----------------------------------+
              | factor-graph-checks-anti-commons/ |
              | <sub>/<name>.csv                  |
              +-----------------------------------+
                                |  latex_table.py
                                v
              +-----------------------------------+
              | factor_graph_table.txt            |
              +-----------------------------------+
```

- `check_factor_graphs.py`, per circuit: strip the noise, measure out, inject the noise,
  build the factor graph, run the checks.
- The CSV folder is below `external-circuits/`; `latex_table.py` writes the table
  into it.

`external-circuits/` is at the repository root and is git-ignored: the
circuits of other works (Gidney, Bhardwaj, tqec) are not part of this
repository.

## Files

| File | Contents |
|---|---|
| `check_factor_graphs.py` | Prepares each circuit of a folder and writes its findings as a CSV (columns in its docstring) |
| `qec_atom_circuits.py` | Writes this repository's full-shot circuits (gross [[144,12,12]], one-bit teleportation), to check beside the others |
| `latex_table.py` | The CSVs of the four provenances as one `booktabs` LaTeX table |

## Conventions

The checks are `alg_decoder.loss.diagnostics`, which
`alg_decoder.loss.graph.factor_graph` also runs, as logged warnings, whenever it builds
a graph. The findings, as the CSVs name them:

- `degenerate`: a loss mechanism on two or more nodes of its wire.
- `inexact_average`: a node whose prior averages unequal edge probabilities
  p_{e,k} over its locations, counted per node kind.
- `multi_patch`: two wires that share two or more correlated pairs; the summary
  also gives the girth of the patches' wire graph.
- `shared_gate_cell`: a location two or more correlated pairs end on.

## Usage

```
python scripts/logic-factor-graphs/qec_atom_circuits.py
python scripts/logic-factor-graphs/check_factor_graphs.py --anti-commons
python scripts/logic-factor-graphs/latex_table.py
```

`--max-qubits N` leaves out the larger circuits, whose DEM maps are slow to build.
