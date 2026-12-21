# `scripts/prior_mismatch`

The linear approximation DEM against the exact model of a shot, on the gross-code
memories: how far the decoder's priors are from the exact ones, the three differences
in mechanisms, the logical error rate under exact and approximate priors on the same
shots, and erase-determined against the random readout of earlier work. The study
drives the decoder with its own loop (per-shot priors, losses forced on the sampler).

## Data Flow

```
               +-------------------------------------+
               | points.py                           |
               | circuit of a point (memory, rate)   |
               +-------------------------------------+
                                  |
               +------------------+------------------+
               |                                     |
               v                                     v
+------------------------------+      +------------------------------+
| model.py                     |      | losses.py, truth.py          |
| our model, from the          |      | losses drawn and forced,     |
| decoder's DemContext         |      | exact DEM of the shot        |
+------------------------------+      +------------------------------+
               |                                     |
               +------------------+------------------+
                                  |
                                  v
               +-------------------------------------+
               | census.py, gauge.py                 |
               | both models modulo our gauge,       |
               | class by class                      |
               +-------------------------------------+
                                  |
               +------------------+------------------+
               |                                     |
               v                                     v
+------------------------------+      +------------------------------+
| run_census.py                |      | oracle_arms.py               |
| TV, KL per shot              |      | per-shot priors (oracle.py), |
| (divergence.py)              |      | decode, ML, score            |
+------------------------------+      +------------------------------+
               |                                     |
               +------------------+------------------+
                                  |
                                  v
               +-------------------------------------+
               | figures.py, plots.py                |
               | tables in data/, images in plots/   |
               +-------------------------------------+
```

- `oracle_arms.py` runs in phases: `prep` (per-shot priors of each arm), `decode`
  (`decode.py`), `ml` (`fallback.py`); `score.py` and `stats.py` then pair the arms
  on the same shots.
- Tables: `data/*.json`, `vote_fig3*/data/*.json`. Images: `plots/*.png`.

The mechanism checks reuse the same draw and models and write their own tables.

## Files

| File | Contents |
|---|---|
| `__init__.py` | Package summary. |
| `points.py` | The study's points, their circuits and DEM contexts, and the key a shot is drawn from. |
| `losses.py` | A circuit's loss sites, a shot's loss events, and the circuit with them forced. |
| `truth.py` | The exact DEM of one shot's losses. |
| `model.py` | Our model (the linear approximation DEM) read off the decoder's `DemContext`. |
| `gauge.py` | GF(2) gauge spans; mechanism lists reduced, merged and compared modulo a span. |
| `divergence.py` | KL and total variation of one shot's comparison. |
| `census.py` | One shot's two models, with the per-shot checks. |
| `run_census.py` | The census over points and loss scales (CPU). |
| `oracle.py` | Per-shot decoder priors from the known losses, per arm. |
| `decode.py` | Whole shots decoded under one arm, a segment of the cascade at a time. |
| `fallback.py` | The ML full-shot decoder behind the cascade. |
| `score.py` | Every arm scored on the same shots and paired against a reference arm. |
| `stats.py` | Wilson intervals and the exact paired test. |
| `oracle_arms.py` | The oracle runs: phases `prep`, `anchor`, `decode`, `ml`, `scan`, `extension`, `anchor-all`, `summary`. |
| `prep_points.sh` | Runs `oracle_arms prep` for several points, one process per point. |
| `decode_points.sh` | Runs anchor, decode, ml and summary for several points on one card. |
| `complete.py` | The classes ours lacks as extra columns (arms `Eall`, `Eoff`). |
| `every_class.py` | `Eall` against `Eoff` and `E` on the X memory. |
| `gauge_excess.py` | Extra and reachable directions of our gauge on drawn shots. |
| `gauge_scan.py` | The same on every decoded shot. |
| `reach_vs_lost.py` | Shots with a reachable direction against the atoms lost, and the fit. |
| `gauge_arms.py` | Shots holding a reachable direction decoded with and without it. |
| `reach_bound.py` | That effect relative to each point's logical error rate. |
| `pair_census.py` | Every loss location and pair of locations against the exact model, up to automorphisms. |
| `extra_sources.py` | Where the extra directions come from: determined and twice-lost readouts. |
| `always_opposite.py` | The random readout of earlier work against erase-determined, decoded. |
| `always_opposite_reach.py` | Reachable directions under each rule. |
| `surface_rules.py` | The two rules on the rotated surface code, decoded by most likely error. |
| `figures.py` | Command line of the figures and their tables (`tv`, `ler`, `rates`). |
| `plots.py` | Table reduction and drawing for `figures.py`. |
| `data/`, `vote_fig3/`, `vote_fig3_exact/` | Result tables (generated; do not edit). |

## Paper item to script

| Paper item | Script (table) |
|---|---|
| Prior-mismatch figure (a), total variation | `run_census`, `figures tv` (`data/tv_vs_lost_atoms.json`) |
| Prior-mismatch figure (b), LER ratios, and the bounds the text states on them | `oracle_arms`, `figures ler`, `figures rates` (`vote_fig3_exact/data/`) |
| No missing gauge vector on decoded shots; the appendix figure of shots with a reachable vector against atoms lost | `gauge_scan`, `reach_vs_lost` (`data/reach_vs_lost.json`) |
| Where Pauli mechanisms are missing; how many losses a reachable vector needs | `pair_census` (`data/pair_census_{Z,X}.json`) |
| Adding the missing Pauli mechanisms | `oracle_arms` arms `Eall`/`Eoff`, `every_class` (`vote_fig3/data/every_class.json`) |
| Removing the reachable vectors | `gauge_arms`, `reach_bound` (`data/reach_bound.json`) |
| Determined readouts of the memories | `extra_sources census` (`data/extra_sources.json`) |
| Erase-determined against the random outcome: where they differ, LER ratio, reachable share | `always_opposite`, `always_opposite_reach` (`data/always_opposite*.json`) |
| The rotated surface-code comparison | `surface_rules` (`data/surface_rules.json`) |

## Conventions

- **Rates.** A point's `per` (in directory names, `--per`, and `per` fields) is the
  study's physical error rate; the paper's p is twice it (`paper_p` in the tables).
- **Terms.** "Ours" is the linear approximation DEM. Comparing classes modulo our gauge:
  a *finite shift* is a class both models hold, a *phantom* one only ours holds, a *new*
  class one only the exact model holds (a missing Pauli mechanism). An *extra direction*
  is an extra gauge vector; a *costly* one is reachable. *Coverage* means no gauge
  vector is missing.
- **Arms** (`oracle_arms`): `A` the shipped cascade, `B` our priors with the true loss
  locations, `E` the exact priors. A failure is a wrong accept, or an unaccepted shot
  the ML decoder answers wrongly.
- **Seeding.** A shot's draw depends only on the run's seed, the block, the row and,
  under the `point` seeding, the memory and rate (`points.shot_key`), so two tags of
  one seeding and seed hold the same shots.

## Usage

From the repository root, with QEC-Atom installed in editable mode (`points.py` finds
the code file through `qec_atom.__file__`), a GPU for the decodes, and matplotlib for the
figures. Run data go to `runs/prior_mismatch/`; every phase resumes. Each module's
`--help` gives its options.

```
python -m scripts.prior_mismatch.run_census --tag <census> --shots 200 --workers 24
python -m scripts.prior_mismatch.figures tv --tag <census>
TAG=<run> PERS="0.002 0.004" BLOCKS=8 bash scripts/prior_mismatch/prep_points.sh
GPU=0 TAG=<run> ARMS="E B A" POINTS="Z:0.002 X:0.002 Z:0.004 X:0.004" \
    bash scripts/prior_mismatch/decode_points.sh
python -m scripts.prior_mismatch.figures ler --tag <run> --census <census> --arms E B A
python -m scripts.prior_mismatch.figures rates
```
