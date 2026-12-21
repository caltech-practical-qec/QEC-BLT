# `src/decoder_eval`

Evaluation of decoders on precomputed datasets. The package opens an LMDB dataset
against its QEC-Atom context, runs a cascade of decoders over one rank's full shots or
streams, and writes per-rank shards that `reduce` adds up into logical error rates,
per-stage statistics and the lists of failed and unaccepted items. It imports
QEC-Atom and numpy only, not the decoder packages, torch or cupy; the decoders satisfy
`protocol.py` structurally.

## Data Flow

```
                       +----------------------------------------+
                       | LMDB dataset                           |
                       +----------------------------------------+
                                           |  open_shots / open_streams
                                           v
                       +----------------------------------------+
                       | shots / Streams (data.py)              |
                       | checked against the context            |
                       +----------------------------------------+
                                           |  read, pad (reader thread)
                                           v
next entry or window   +----------------------------------------+
  +------------------> | buffers (cascade.py)                   |
  |                    | one per (entry, kind)                  |
  |                    +----------------------------------------+
  |                                        |  launch rule
  |                                        v
  |                    +----------------------------------------+
  |                    | Pool.run (pool.py)                     |
  |                    | decoder.predict                        |
  |                    +----------------------------------------+
  |                                        |
  |                                        v
  |                    +----------------------------------------+
  +------------------- | route (cascade.py)                     |
                       | commit, or pass on                     |
                       +----------------------------------------+
                                           |  write_shard, one per part
                                           v
                       +----------------------------------------+
                       | shard_*.npz (results.py)               |
                       +----------------------------------------+
                                           |  reduce
                                           v
                       +----------------------------------------+
                       | summary.json, failed_shots.npz,        |
                       | unaccepted_shots.npz, acceptance.npz   |
                       +----------------------------------------+
```

- `rank_indices` and `part_ranges` cut a rank's items into parts. The loop runs once
  per part, `Checkpointer` saves it periodically, and it ends in one `RankResult`.
- route: an accepted row commits and its stream moves to the next window; a rejected
  row moves to the next entry, or commits with -1 at the last entry.
- `reduce` runs once every shard exists.

## Files

| File | Contents |
|---|---|
| `protocol.py` | `FullShotDecoder` and `WindowDecoder` protocols and their contract; `LookbackWindowInputData` |
| `data.py` | Open datasets against a context; read shots and windows by index; split items over ranks and parts |
| `cascade.py` | `Entry`, the launch rule and routing; `run_streams`, `run_full_shot` and their per-part variants |
| `pool.py` | Device residency of the decoders under a `DeviceBudget`: LRU unloading, retry on out of memory |
| `checkpoint.py` | `Checkpointer`, `RunState`: a part's run saved periodically and continued by a later attempt |
| `results.py` | `RankResult`, shard files with partial reductions, and `reduce` into the run's files |
| `acceptance.py` | The sparse acceptance record of a full-shot run, and reuse of a shared cascade prefix |
| `latency.py` | Latency statistics of a batch-1 run per entry, window kind and window |
| `__init__.py` | Package docstring; nothing is re-exported |

## Conventions

- **Entries are stages.** The cascade is the paper's algorithmic-neural decoder stack,
  and an `Entry` is one of its stages (ML pre-filter, BP, ML fallback). `accept` holds,
  per item and window, the index of the accepting entry, or -1 when none accepted and
  the last entry's answer was committed. The post-selected rates leave those items out.
- **A full shot is a stream of one window** of kind `full_shot`, without imprint. In
  a full-shot run, the summary's stream counts count shots.
- **Ranks, parts, shards.** `rank_indices` gives each rank a contiguous share of the
  items; `part_ranges` cuts it into parts, decoded in turn under one `Pool`; each part
  writes one shard. `reduce` returns None until every part of every rank exists.
- **Threads.** Only the calling thread touches decoders. LMDB is read from one thread
  at a time: the reader thread, or the calling thread at `prefetch=0`.
- **Reproducibility.** With decoders whose output for a row depends on no other row (as
  `protocol.py` requires), per-item results do not depend on the part size or on a
  resume from a checkpoint; only the launches differ. Output files hold no timestamps.
- **Prefix reuse.** A full-shot run whose cascade starts with the entries of an
  earlier run decodes only the shots those entries rejected (`Acceptance.part`,
  `rebase`, `write_shard(..., reused=...)`). `deploy/reuse.py` decides which earlier
  run qualifies.

## Usage

```python
streams = open_streams(path, window_context, commit_units, buffer_units)
# no boundary model is released: the shipped `MLWindowDecoder` takes body windows only
body = frozenset({WindowKind.BODY})
entries = [Entry("ml", ml, batch, kinds=body), Entry("bp", bp, batch),
           Entry("fallback", ml2, batch, kinds=body)]
parts = part_ranges(rank_indices(len(streams), rank, world), part_items)
for p, result in enumerate(run_stream_parts(entries, streams, parts)):
    write_shard(run_dir, rank, world, result, part=p, parts=len(parts))
summary = reduce(run_dir, num_items=len(streams), num_rounds=num_rounds)
```
