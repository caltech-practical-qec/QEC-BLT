# `src/alg_decoder/dem_tools`

Builds the detector error model (DEM) the decoders take from a noisy stim circuit with
atom loss (`I_ERROR`, `II_ERROR`). Besides Pauli mechanisms, its DEM has loss
mechanisms: the ways a lost atom shows up in the detectors. The output is a `DemContext`;
`windows/` cuts it into window DEMs.

## Data Flow

```
+----------------------------------+
| stim circuit with atom loss      |
+----------------------------------+
                 |  circuit_to_map/ (stage 1)
                 v
+----------------------------------+
| DemMap                           |
| noise-independent, cached        |
+----------------------------------+
                 |  map_to_context/ (stage 2)
                 v
+----------------------------------+      +-------------------+
| DemContext                       | ---> | Decoder           |
| one DEM at one noise point       |      | (full shot)       |
+----------------------------------+      +-------------------+
                 |  windows/
                 v
+----------------------------------+      +-------------------+
| WindowPlan                       | ---> | Decoder           |
| windows, contexts, kinds         |      | (per window kind) |
+----------------------------------+      +-------------------+
```

- Stage 1 runs once per circuit structure and is slow (one stim DEM per loss
  location); `alg_decoder.problem.dem_map` caches the `DemMap`.
- Stage 2 runs per noise point and is fast; it builds the `"ladder"` or the `"linear"`
  model.

`stim_to_context(circuit)` runs both stages at the circuit's own noise. A lossless circuit
takes the same path and yields a context with an empty loss block;
`map_to_context.lossless_context(H, L, priors)` builds one from matrices.

## Files

| File | Contents |
|---|---|
| `__init__.py` | `stim_to_context`; lazy exports of the main names |
| `context.py` | `DemContext`, the decoder's input; twin pairs, circuit stamp, ladder index |
| `store.py` | Save and load a `DemContext` as one stamped npz (used by tests) |
| `cross_check.py` | Check sampled loss slots of a map against stim (used by tests) |
| `circuit_meas.py` | Measurement indices of a flattened circuit, for `windows/` |
| `circuit_to_map/__init__.py` | `circuit_to_map`: stage 1 driver |
| `circuit_to_map/circuit.py` | Read, SWAP-relabel, check, structure-hash a circuit; read its noise |
| `circuit_to_map/locations.py` | Group loss slots into loss locations on wires |
| `circuit_to_map/splice.py` | Build the noiseless circuit with one atom lost |
| `circuit_to_map/loss_dems.py` | One stim DEM per loss location; lost-readout models |
| `circuit_to_map/loss_mechanisms.py` | Loss mechanisms and the location -> mechanism edges |
| `circuit_to_map/ladder.py` | The ladder of every wire: rounds, members, common errors |
| `circuit_to_map/pauli.py` | Pauli map: noise channels -> components -> mechanisms |
| `circuit_to_map/correlated.py` | The loss locations of each `II_ERROR` pair |
| `circuit_to_map/dem_map.py` | `DemMap`, with npz save and load |
| `map_to_context/__init__.py` | `map_to_context`, `context_from_priors`, `lossless_context` |
| `map_to_context/noise.py` | Pick and validate the noise point |
| `map_to_context/priors.py` | Pauli priors, location hazards and priors, loss LLRs |
| `map_to_context/rounds.py` | Round and cell priors |
| `map_to_context/members.py` | Member, dummy-edge, common and all-round probabilities |
| `map_to_context/pairs.py` | Correlated-loss pair factors |
| `map_to_context/linear.py` | What the linear loss model changes |
| `map_to_context/assemble.py` | Assemble the `DemContext` |
| [`windows/`](windows/README.md) | Window layout, kinds, plans and streaming |

## Conventions

- **Imports.** The package imports no other part of `alg_decoder` and nothing from
  QEC-Atom. `context.py` is stim-free and is the only module the decoder core imports.
- **Loss models.** Both models are built on the paper's linear approximation DEM.
  `"ladder"` (the default) gives the loss-aware factor graph. `"linear"` gives the
  paper's prior-averaged DEM: no ladder and no correlated factors, every loss mechanism
  a plain variable at its static prior.
- **Slot, loss location, wire.** Each `I_ERROR` target is a loss slot. A loss location
  merges a qubit's slots between barriers (two-qubit gates, measurements, `II_ERROR`).
  A wire is a qubit from its reset to the measurement that heralds its loss; its loss
  locations are contiguous.
- **SWAP is atom transport.** SWAPs are removed and later targets relabeled to the atom
  now at each site.
- **Indices.** A global mechanism index puts Pauli mechanisms first; loss mechanism c
  is column `num_mech_pauli + c`. Loss arrays in a context are indexed by c.
- **Lost readout.** The data record a lost measurement as 0. Under the default
  `"erase_determined"`, readouts the detectors determine are compiled as erased;
  `"zeroed"` compiles every lost readout as 0. The model is part of the map's cache
  key and stamped on the context.
- **Noiseless `MPP`.** A noiseless Pauli-product measurement is accepted: it heralds no
  loss and reads a lost atom as erased. A circuit ending on such measurements needs a
  later single-qubit measurement of each atom to herald its loss.
- **Anti-commons** (`anti_commons=True`, off by default) put suffix-support loss errors
  on inverted common factors. No decoder kernel supports them yet; the decoder and
  `windows/` refuse such DEMs.
- **Twin pairs** (a Pauli and a loss mechanism identical in H and L) are derived once on
  the whole DEM; a window keeps the whole DEM's pairs.
