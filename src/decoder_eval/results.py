"""
The result of one rank's run, its shard files, and the reduction of every shard.

A rank writes one shard per part of its items (`shard_name`), atomically, holding the
part's per-item arrays and its partial reduction (the `reduce_*` arrays, `_Partial`):
counts and sums over the part, the runs of its indices, the items with a block error,
its unaccepted windows and, for a full-shot part, its acceptance record
(`decoder_eval.acceptance`). `reduce` reads only the partial reductions, so its
memory does not grow with the dataset. Its files depend on the shard files alone,
byte for byte, so ranks that finish together need no lock. A part that reused a
prefix of its cascade (`write_shard`'s `reused`) holds per-item arrays of the shots
it decoded only; its partial reduction and record cover the whole part.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import re
import uuid
import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import cast

import numpy as np
import numpy.typing as npt
from qec_atom.evaluation import compute_block_errors, compute_ler_metrics

from decoder_eval.acceptance import ACCEPTANCE, Reused

__all__ = [
    "LAUNCH_DTYPE",
    "UNACCEPTED",
    "RankResult",
    "rank_shards",
    "read_items",
    "read_shard",
    "rebase",
    "reduce",
    "shard_name",
    "write_shard",
]

Summary = dict[str, object]

_SHARD = re.compile(r"shard_(\d{4})_of_(\d{4})_part_(\d{4})_of_(\d{4})\.npz")
#: what a directory with shards of another run must do
_FIX = "delete those shards or use a new run directory"
#: zip entries carry this date, so a file's bytes depend on its arrays only
_EPOCH = (1980, 1, 1, 0, 0, 0)
#: the sums of a partial reduction: items, windows over the items, block errors,
#: accepted items, silently wrong items, launched rows, launch width
_COUNTS = ("items", "windows", "block_errors", "accepted", "wrong", "rows", "width")
#: the file `reduce` writes the unaccepted windows to
UNACCEPTED = "unaccepted_shots.npz"
#: per entry, as `summary.json` names them
_ENTRY_COUNTS = ("windows_seen", "windows_accepted", "launches", "cold_launches")
_ENTRY_SECONDS = ("seconds", "load_seconds")

#: One launch of the cascade. `index` and `window` name its first row's stream
#: (global index) and window, which identify the window of a batch-1 launch.
LAUNCH_DTYPE = np.dtype(
    [
        ("entry", np.int16),
        ("kind", "U16"),
        ("rows", np.int32),
        ("width", np.int32),
        ("seconds", np.float64),
        ("cold", np.bool_),
        ("load_seconds", np.float64),
        ("index", np.int64),
        ("window", np.int32),
    ]
)


@dataclasses.dataclass(frozen=True)
class RankResult:
    """
    What one rank's run decoded.

    Attributes:
        index: int64 `[n]`, the global shot or stream index of each row.
        pred: bool `[n, n_obs]`, the predicted logical flip.
        target: bool `[n, n_obs]`, the true observables.
        accept: int8 `[n, n_windows]`, the entry (index into `entries`) that
            accepted each window, -1 where none did and the last entry's answer
            was committed.
        launches: `LAUNCH_DTYPE` `[n_launches]`, one row per decoder call.
        entries: The entry names, in cascade order.
        wall_seconds: Wall time of the run.

    """

    index: npt.NDArray[np.int64]
    pred: npt.NDArray[np.bool_]
    target: npt.NDArray[np.bool_]
    accept: npt.NDArray[np.int8]
    launches: npt.NDArray[np.void]
    entries: tuple[str, ...]
    wall_seconds: float


def rebase(result: RankResult, entries: Sequence[str], prefix: int) -> RankResult:
    """
    Number the result of a run of `entries[prefix:]` as one of the whole cascade.

    Args:
        result: The result of the run of `entries[prefix:]`.
        entries: The whole cascade's entry names.
        prefix: The number of leading entries the run left out.

    Returns:
        `result` with `accept` and the launches' `entry` moved up by `prefix`,
        and `entries` as its entry names.

    """
    launches = result.launches.copy()
    launches["entry"] += prefix
    accept = np.where(result.accept >= 0, result.accept + prefix, -1)
    return dataclasses.replace(
        result,
        accept=accept.astype(np.int8),
        launches=launches,
        entries=tuple(entries),
    )


def _write_atomic(path: Path, write: Callable[[Path], object]) -> None:
    """Write through a temporary file in the same directory and rename it."""
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _write_npz(path: Path, arrays: dict[str, npt.NDArray[np.generic]]) -> None:
    """Save arrays as an uncompressed `.npz` whose bytes depend on the arrays only."""

    def write(tmp: Path) -> None:
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as archive:
            for name, array in arrays.items():
                info = zipfile.ZipInfo(f"{name}.npy", date_time=_EPOCH)
                with archive.open(info, "w", force_zip64=True) as file:
                    np.lib.format.write_array(file, array, allow_pickle=False)  # type: ignore[no-untyped-call]  # unannotated in numpy's stub

    _write_atomic(path, write)


def shard_name(rank: int, world: int, part: int = 0, parts: int = 1) -> str:
    """The file name of part `part` of `parts` of rank `rank` of `world`."""
    return f"shard_{rank:04d}_of_{world:04d}_part_{part:04d}_of_{parts:04d}.npz"


def write_shard(
    run_dir: str | Path,
    rank: int,
    world: int,
    result: RankResult,
    *,
    part: int = 0,
    parts: int = 1,
    reused: Reused | None = None,
) -> Path:
    """
    Write one part of a rank's result with its partial reduction, atomically.

    The file is `shard_name(rank, world, part, parts)`.

    Args:
        run_dir: The run directory, created when missing.
        rank: This rank.
        world: The number of ranks.
        result: The part's result; with `reused`, of the shots the part decoded,
            numbered in the whole cascade (`rebase`).
        part: The part, in `[0, parts)`.
        parts: The number of parts of this rank.
        reused: What the part took from another run's acceptance record
            (`Acceptance.part`); the partial reduction then covers the whole
            part. None: the part decoded every item.

    Returns:
        The shard's path.

    Raises:
        ValueError: When `part` is not in `[0, parts)`.

    """
    if not 0 <= part < parts:
        raise ValueError(f"part {part} is not one of {parts} parts")
    path = Path(run_dir) / shard_name(rank, world, part, parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_npz(
        path,
        {
            "index": result.index,
            "pred": result.pred,
            "target": result.target,
            "accept": result.accept,
            "launches": result.launches,
            "entries": np.array(result.entries, dtype=str),
            "wall_seconds": np.asarray(result.wall_seconds, dtype=np.float64),
            **_partial(result, reused),
        },
    )
    return path


def read_shard(path: str | Path) -> RankResult:
    """Read a shard that `write_shard` wrote."""
    with np.load(path, allow_pickle=False) as shard:
        return RankResult(
            index=shard["index"],
            pred=shard["pred"],
            target=shard["target"],
            accept=shard["accept"],
            launches=shard["launches"],
            entries=tuple(str(name) for name in shard["entries"]),
            wall_seconds=float(shard["wall_seconds"]),
        )


@dataclasses.dataclass(frozen=True)
class _Layout:
    """The shards of a run directory: one world, per rank one part count."""

    world: int | None
    #: rank -> (its part count, part -> path)
    ranks: dict[int, tuple[int, dict[int, Path]]]

    def complete(self) -> bool:
        """Whether every part of every rank exists."""
        return self.world is not None and all(
            r in self.ranks and len(self.ranks[r][1]) == self.ranks[r][0]
            for r in range(self.world)
        )


def _parse(run_dir: Path) -> dict[Path, tuple[int, int, int, int]]:
    """`(rank, world, part, parts)` of every shard file, checked to be in range."""
    names: dict[Path, tuple[int, int, int, int]] = {}
    for path in sorted(run_dir.glob("shard_*.npz")):
        match = _SHARD.fullmatch(path.name)
        if match is None:
            raise ValueError(
                f"{path} is not named shard_<rank>_of_<world>_part_<part>_of_<parts>"
                f".npz (an older run's shard?); {_FIX}"
            )
        rank, world, part, parts = (int(g) for g in match.groups())
        if rank >= world or part >= parts:
            raise ValueError(f"{path} names a rank or part out of range; {_FIX}")
        names[path] = (rank, world, part, parts)
    return names


def _layout(run_dir: Path) -> _Layout:
    """
    Read the shard names of `run_dir`.

    Raises:
        ValueError: On a shard of another name scheme, shards of several worlds, or
            a rank with shards of several part counts.

    """
    names = _parse(run_dir)
    worlds = sorted({world for _, world, _, _ in names.values()})
    if len(worlds) > 1:
        raise ValueError(f"{run_dir} holds shards of worlds {worlds}; {_FIX}")
    counts: dict[int, set[int]] = {}
    for rank, _, _, parts in names.values():
        counts.setdefault(rank, set()).add(parts)
    for rank, seen in counts.items():
        if len(seen) > 1:
            raise ValueError(
                f"{run_dir} holds shards of rank {rank} with part counts "
                f"{sorted(seen)} (the part size changed between attempts?); {_FIX}"
            )
    ranks: dict[int, tuple[int, dict[int, Path]]] = {
        rank: (seen.pop(), {}) for rank, seen in counts.items()
    }
    for path, (rank, _, part, _) in names.items():
        ranks[rank][1][part] = path
    return _Layout(worlds[0] if worlds else None, ranks)


def rank_shards(
    run_dir: str | Path, rank: int, world: int, parts: int
) -> dict[int, Path]:
    """
    The shards rank `rank` already wrote to `run_dir`, by part, for a resume.

    Args:
        run_dir: The run directory; it need not exist.
        rank: This rank.
        world: The number of ranks.
        parts: This rank's number of parts.

    Returns:
        `{part: path}` of the parts whose files exist.

    Raises:
        ValueError: On a shard of another name scheme or another world, or of
            this rank at another part count.

    """
    layout = _layout(Path(run_dir))
    if layout.world is not None and layout.world != world:
        raise ValueError(
            f"{run_dir} holds shards of world {layout.world}, not {world}; {_FIX}"
        )
    count, found = layout.ranks.get(rank, (parts, {}))
    if count != parts:
        raise ValueError(
            f"{run_dir} holds shards of rank {rank} with part counts {[count]}, "
            f"not {parts} (the part size changed between attempts?); {_FIX}"
        )
    return dict(found)


def _rate(errors: int, shots: int, num_rounds: int) -> dict[str, object]:
    """LER and LER per round with Wilson intervals; None for a rate of no shots."""
    metrics = compute_ler_metrics(errors, shots, None, num_rounds, "")
    out: dict[str, object] = {"num_shots": shots, "block_errors": errors}
    for name in (
        "ler",
        "ler_lower",
        "ler_upper",
        "ler_per_round",
        "ler_per_round_lower",
        "ler_per_round_upper",
    ):
        value = float(getattr(metrics, name))
        out[name] = None if math.isnan(value) else value
    return out


@dataclasses.dataclass(frozen=True)
class _Partial:
    """
    The partial reduction of one part, as `write_shard` stored it: sums over its
    items and launches that `reduce` adds up over the parts.

    Attributes:
        entries: The entry names, in cascade order.
        wall_seconds: Wall time of the part.
        counts: int64 `[len(_COUNTS)]`, the sums `_COUNTS` names.
        num_windows: Windows per item.
        entry_counts: int64 `[n_entries, len(_ENTRY_COUNTS)]`.
        entry_seconds: float64 `[n_entries, len(_ENTRY_SECONDS)]`.
        index_runs: int64 `[n_runs, 2]`, `_index_runs` of the part's indices.
        failed: int64 `[n_failed]`, indices of the items with a block error, ascending.
        reused: The part's items taken from another run's acceptance record.
        fallback: The part's acceptance record, `(fallback_index,
            fallback_entry)`; None when the shard holds none (a windowed part).
        unaccepted: The part's windows no entry accepted, `(index, window)`:
            int64 `[m]` the item and int32 `[m]` the window's position in it,
            ordered by item, then window; None when the shard holds none.

    """

    entries: tuple[str, ...]
    wall_seconds: float
    counts: npt.NDArray[np.int64]
    num_windows: int
    entry_counts: npt.NDArray[np.int64]
    entry_seconds: npt.NDArray[np.float64]
    index_runs: npt.NDArray[np.int64]
    failed: npt.NDArray[np.int64]
    reused: int
    fallback: tuple[npt.NDArray[np.int64], npt.NDArray[np.int8]] | None
    unaccepted: tuple[npt.NDArray[np.int64], npt.NDArray[np.int32]] | None


def _index_runs(index: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
    """
    The runs `[start, stop)` of consecutive values of the sorted `index`, int64
    `[n_runs, 2]`; a repeated index starts a new run, so the runs overlap.
    """
    ordered = np.sort(index)
    if len(ordered) == 0:
        return np.empty((0, 2), dtype=np.int64)
    cut = np.flatnonzero(np.diff(ordered) != 1) + 1
    starts = ordered[np.r_[0, cut]]
    stops = ordered[np.r_[cut - 1, len(ordered) - 1]] + 1
    return np.stack([starts, stops], axis=1).astype(np.int64)


def _partial(
    result: RankResult, reused: Reused | None
) -> dict[str, npt.NDArray[np.generic]]:
    """
    The shard arrays of the partial reduction of a part (`_Partial`): of `result`
    alone, or with `reused` of `result` and what the part took from another run.
    """
    wrong = (result.pred != result.target).any(axis=1)
    accepted = (result.accept >= 0).all(axis=1)
    errors, _ = compute_block_errors(result.pred, result.target)
    launches = result.launches
    n = len(result.entries)
    entry = launches["entry"].astype(np.intp)

    def by_entry(values: npt.NDArray[np.generic]) -> npt.NDArray[np.float64]:
        return cast(
            "npt.NDArray[np.float64]", np.bincount(entry, weights=values, minlength=n)
        )

    counts = [
        len(result.index),
        result.accept.size,
        errors,
        int(accepted.sum()),
        int((wrong & accepted).sum()),
        int(launches["rows"].sum()),
        int(launches["width"].sum()),
    ]
    entry_counts = [
        by_entry(launches["rows"]),
        np.bincount(result.accept[result.accept >= 0], minlength=n),
        np.bincount(entry, minlength=n),
        by_entry(launches["cold"]),
    ]
    entry_seconds = [by_entry(launches["seconds"]), by_entry(launches["load_seconds"])]
    rows, windows = np.nonzero(result.accept < 0)
    by_item = np.lexsort((windows, result.index[rows]))
    arrays: dict[str, npt.NDArray[np.generic]] = {
        "reduce_counts": np.array(counts, dtype=np.int64),
        "reduce_num_windows": np.asarray(result.accept.shape[1], dtype=np.int64),
        "reduce_entry_counts": np.stack(entry_counts, axis=1).astype(np.int64),
        "reduce_entry_seconds": np.stack(entry_seconds, axis=1),
        "reduce_index_runs": _index_runs(result.index),
        "reduce_failed": np.sort(result.index[wrong]).astype(np.int64),
        "reduce_reused": np.asarray(0, dtype=np.int64),
        "reduce_unaccepted_index": result.index[rows][by_item].astype(np.int64),
        "reduce_unaccepted_window": windows[by_item].astype(np.int32),
    }
    if result.accept.shape[1] == 1:
        fell = result.accept[:, 0] != 0
        order = np.argsort(result.index[fell], kind="stable")
        arrays["reduce_fallback_index"] = result.index[fell][order].astype(np.int64)
        arrays["reduce_fallback_entry"] = result.accept[fell, 0][order]
    return arrays if reused is None else _with_reused(arrays, reused)


def _with_reused(
    arrays: dict[str, npt.NDArray[np.generic]], reused: Reused
) -> dict[str, npt.NDArray[np.generic]]:
    """
    The partial reduction of a whole part: `arrays`, of the shots the part decoded
    (all of them rejected by the shared prefix), plus the shots `reused` holds.
    """
    counts = arrays["reduce_counts"].astype(np.int64)
    entry_counts = arrays["reduce_entry_counts"].astype(np.int64)
    items, prefix = len(reused.items), reused.prefix
    taken = items - int(counts[0])
    failed = len(reused.failed)
    # a reused shot is one window, accepted; one with a block error is silently wrong
    added = np.array([taken, taken, failed, taken, failed, 0, 0], dtype=np.int64)
    by_entry = np.bincount(reused.fallback_entry, minlength=len(entry_counts))
    by_entry[0] += taken - len(reused.fallback_index)
    seen = items - np.concatenate([[0], np.cumsum(by_entry)[: prefix - 1]])
    entry_counts[:prefix, _ENTRY_COUNTS.index("windows_seen")] = seen
    entry_counts[:, _ENTRY_COUNTS.index("windows_accepted")] += by_entry
    index = np.concatenate([arrays["reduce_fallback_index"], reused.fallback_index])
    entry = np.concatenate([arrays["reduce_fallback_entry"], reused.fallback_entry])
    order = np.argsort(index, kind="stable")
    runs = [[reused.items.start, reused.items.stop]] if items else []
    decoded_failed = arrays["reduce_failed"]
    return arrays | {
        "reduce_counts": counts + added,
        "reduce_entry_counts": entry_counts,
        "reduce_index_runs": np.array(runs, dtype=np.int64).reshape(-1, 2),
        "reduce_failed": np.sort(np.concatenate([decoded_failed, reused.failed])),
        "reduce_reused": np.asarray(taken, dtype=np.int64),
        "reduce_fallback_index": index[order],
        "reduce_fallback_entry": entry[order].astype(np.int8),
    }


def _read_partial(path: Path) -> _Partial:
    """Read the partial reduction of a shard, and none of its per-item arrays."""
    with np.load(path, allow_pickle=False) as shard:
        return _Partial(
            entries=tuple(str(name) for name in shard["entries"]),
            wall_seconds=float(shard["wall_seconds"]),
            counts=shard["reduce_counts"],
            num_windows=int(shard["reduce_num_windows"]),
            entry_counts=shard["reduce_entry_counts"],
            entry_seconds=shard["reduce_entry_seconds"],
            index_runs=shard["reduce_index_runs"],
            failed=shard["reduce_failed"],
            reused=int(shard["reduce_reused"]) if "reduce_reused" in shard else 0,
            fallback=(shard["reduce_fallback_index"], shard["reduce_fallback_entry"])
            if "reduce_fallback_index" in shard
            else None,
            unaccepted=(
                shard["reduce_unaccepted_index"],
                shard["reduce_unaccepted_window"],
            )
            if "reduce_unaccepted_index" in shard
            else None,
        )


def read_items(path: str | Path) -> npt.NDArray[np.int64]:
    """
    The items a shard holds, as the runs `[start, stop)` of their indices, int64
    `[n_runs, 2]`: one run for a part of consecutive items, none for an empty one.
    """
    with np.load(path, allow_pickle=False) as shard:
        runs: npt.NDArray[np.int64] = shard["reduce_index_runs"]
    return runs


def _check_cover(partials: list[_Partial], num_items: int, first_item: int) -> None:
    """
    Raise unless the parts are of one cascade and hold the `num_items` indices
    from `first_item` on, each once.
    """
    if len({p.entries for p in partials}) != 1:
        cascades = [p.entries for p in partials]
        raise ValueError(f"shards of several cascades: entries {cascades}")
    runs = np.concatenate([p.index_runs for p in partials])
    runs = runs[np.argsort(runs[:, 0], kind="stable")]
    tiled = (
        len(runs) > 0
        and runs[0, 0] == first_item
        and runs[-1, 1] == first_item + num_items
        and np.array_equal(runs[1:, 0], runs[:-1, 1])
    )
    if not (tiled or (len(runs) == 0 and num_items == 0)):
        raise ValueError(
            f"the shards' indices are not the run's {num_items} indices from "
            f"{first_item} on, each once"
        )


def _summary(by_rank: list[list[_Partial]], num_rounds: int) -> Summary:
    """The metrics of the parts' partial reductions, `by_rank` in rank order."""
    partials = [p for parts in by_rank for p in parts]
    items, windows, errors, accepted, wrong, rows, width = (
        int(v) for v in np.sum([p.counts for p in partials], axis=0)
    )
    entry_counts = np.sum([p.entry_counts for p in partials], axis=0)
    entry_seconds = np.sum([p.entry_seconds for p in partials], axis=0)
    walls = [float(sum(p.wall_seconds for p in parts)) for parts in by_rank]
    wall = max(walls, default=0.0)
    reused = sum(p.reused for p in partials)
    post = _rate(wrong, accepted, num_rounds)
    post["discarded"] = items - accepted
    entries = {
        name: {
            **{k: int(v) for k, v in zip(_ENTRY_COUNTS, entry_counts[e], strict=True)},
            **{
                k: float(v)
                for k, v in zip(_ENTRY_SECONDS, entry_seconds[e], strict=True)
            },
        }
        for e, name in enumerate(partials[0].entries)
    }
    return {
        "num_streams": items,
        "num_windows": max(p.num_windows for p in partials),
        "num_rounds": num_rounds,
        "ler": _rate(errors, items, num_rounds),
        "post_selected": post,
        "unaccepted_streams": items - accepted,
        "silently_wrong_streams": wrong,
        "entries": entries,
        "entry_order": list(partials[0].entries),
        "wall_seconds": wall,
        "rank_wall_seconds": walls,
        "windows_per_second": (windows - reused) / wall if wall > 0 else None,
        "reused_items": reused,
        "padding_share": 1 - rows / width if width else 0.0,
    }


def reduce(
    run_dir: str | Path, *, num_items: int, num_rounds: int, first_item: int = 0
) -> Summary | None:
    """
    Add up the partial reductions of every shard into the run's files, atomically.

    Writes `summary.json`; `failed_shots.npz` (`index`, sorted int64 items with a
    block error); `unaccepted_shots.npz` (int64 `index` and int32 `window`, one
    row per window no entry accepted, by item then window; `num_windows`); and
    `acceptance.npz` (`Acceptance`), each of the last two only when every shard
    holds its record.

    Args:
        run_dir: The run directory the ranks wrote their shards to.
        num_items: The run's number of shots or streams.
        num_rounds: Rounds per shot, for the rates per round.
        first_item: Dataset index of the run's first item (of `num_items`).

    Returns:
        The summary, or None while a part of a rank is missing. Keys:
        `num_streams`, `num_windows`, `num_rounds`; `ler` and `post_selected`
        (counts, LER and LER per round with Wilson intervals, over all items or
        the fully accepted ones, plus `discarded`); `unaccepted_streams`;
        `silently_wrong_streams`; `entries` (per entry: windows seen, accepted,
        launches, cold launches, seconds, load seconds); `entry_order`;
        `wall_seconds` (slowest rank); `rank_wall_seconds`; `windows_per_second`
        (reused items left out); `reused_items`; `padding_share`.

    Raises:
        ValueError: If the shards do not form one run covering each index once.

    """
    run_dir = Path(run_dir)
    layout = _layout(run_dir)
    if not layout.complete():
        return None
    by_rank = [
        [_read_partial(path) for _, path in sorted(layout.ranks[rank][1].items())]
        for rank in range(len(layout.ranks))
    ]
    partials = [p for parts in by_rank for p in parts]
    _check_cover(partials, num_items, first_item)
    summary = _summary(by_rank, num_rounds)
    failed = np.sort(np.concatenate([p.failed for p in partials]))
    _write_npz(run_dir / "failed_shots.npz", {"index": failed})
    unaccepted = [p.unaccepted for p in partials if p.unaccepted is not None]
    if len(unaccepted) == len(partials):
        index = np.concatenate([u[0] for u in unaccepted])
        window = np.concatenate([u[1] for u in unaccepted])
        order = np.lexsort((window, index))
        _write_npz(
            run_dir / UNACCEPTED,
            {
                "index": index[order],
                "window": window[order],
                "num_windows": np.asarray(summary["num_windows"], dtype=np.int64),
            },
        )
    fallbacks = [p.fallback for p in partials if p.fallback is not None]
    if len(fallbacks) == len(partials):
        index = np.concatenate([f[0] for f in fallbacks])
        order = np.argsort(index, kind="stable")
        _write_npz(
            run_dir / ACCEPTANCE,
            {
                "entries": np.array(partials[0].entries, dtype=str),
                "fallback_index": index[order],
                "fallback_entry": np.concatenate([f[1] for f in fallbacks])[order],
                "failed": failed,
            },
        )
    text = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    _write_atomic(run_dir / "summary.json", lambda tmp: tmp.write_text(text))
    return summary
