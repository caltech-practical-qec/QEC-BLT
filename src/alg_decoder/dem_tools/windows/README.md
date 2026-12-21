# `src/alg_decoder/dem_tools/windows`

Builds the sliding-window decoding problems of a circuit: the windows over its units,
each window's window DEM (graph and `DemContext`), the grouping of windows into kinds
(prologue, body, epilogue), and what each window commits and hands on as its imprint.
`alg_decoder.window.AlgWindowDecoder` decodes one window per call on a `WindowPlan`;
`decoder_eval.cascade.run_streams` feeds the windows in order.

## Data Flow

`plan.py` builds a `WindowPlan` (`UnitLayout` from `alg_decoder.problem.unit_layout`):

```
                +---------------------------------------+
                | DemContext, circuit, UnitLayout       |
                +---------------------------------------+
                                    |
                                    v
                +---------------------------------------+
                | graphs.py                             |
                | windows, ownership, window graphs     |
                +---------------------------------------+
                                    |
                                    v
                +---------------------------------------+
                | context.py                            |
                | each window's DemContext (restrict)   |
                +---------------------------------------+
                                    |
                                    v
                +---------------------------------------+
                | kinds.py                              |
                | windows grouped into kinds            |
                +---------------------------------------+
                                    |
                +-------------------+-------------------+
                |                                       |
                v                                       v
+--------------------------------+      +--------------------------------+
| per kind:                      |      | per window: spans, kind,       |
| its DemContext                 |      | owned mechanisms, permutation  |
+--------------------------------+      +--------------------------------+
```

Decoding window i:

```
+-------------------------------------+
| detectors, loss flags of window i,  |
| imprint of window i-1               |
+-------------------------------------+
                   |  alg_decoder.window.window_batch
                   v
+-------------------------------------+
| Decoder of the window's kind        |
+-------------------------------------+
                   |  WindowPlan.window_commit
                   v
+-------------------------------------+
| logical flips of the commit,        |
| imprint for window i+1              |
+-------------------------------------+
```

## Files

| File | Contents |
|---|---|
| `__init__.py` | Package docstring. |
| `layout.py` | `UnitLayout`: the units and the windows over them, `(lo, commit, hi)` in units |
| `graphs.py` | windows in measurement coordinates, mechanism ownership, `WindowGraph` slices and their checks |
| `context.py` | `restrict`: a `DemContext` sliced to one window, its loss structure re-indexed |
| `kinds.py` | windows grouped into kinds by mechanism content, with each window's permutation |
| `plan.py` | `WindowPlan`: windows, contexts, kinds, input spans, commit and imprint, fingerprint |
| `stream.py` | a long circuit's windows mapped onto a short template's, and the gated templates |
| `boundary_body_units.py` | counts the body units at either end whose loss mechanisms differ from the body's |
| `unit_dems.py` | the DEM cut into one DEM per unit (`UnitDem`) and the comparison of body units |

## Conventions

- **Units and windows.** QEC-Atom cuts the circuit into units: a prologue, repeated body
  units, and an epilogue (in a teleporting memory, a body unit is the rounds ending in a
  teleportation round). A window holds `commit + buffer` units and commits the first
  `commit`; the next window starts where that commit region ends. Inside this package,
  positions are measurement indices, not rounds.
- **Ownership.** Every error mechanism is committed by exactly one window, the one
  holding its earliest detector. A window decodes every mechanism touching a row it sees,
  but commits only those it owns.
- **Imprint.** The commit's detector values `H[:, commit] xi` on the next window's first
  `imprint_span` units. The next window XORs it onto its detectors. A plan refuses a
  commit reaching past the imprint span or past the next window's commit region, so the
  imprint carries the whole residual.
- **Kinds.** Windows with equal window DEMs share one decoder. Equality is up to a
  permutation of the Pauli mechanisms; loss mechanisms are never permuted. QEC-Atom sizes
  the prologue on the loss layer as well as the Pauli layer, so all body windows are one
  kind; `alg_decoder.problem.check_boundary_units` refuses a structure where this fails.
- **Streaming.** The evaluation decodes a stream through a template plan with one window
  per kind (`alg_decoder.problem.window_problem`). The long-stream path
  (`WindowPlan.schedule(n_windows)`, `stream.py`) and `unit_dems.py` are used by tests
  only.
