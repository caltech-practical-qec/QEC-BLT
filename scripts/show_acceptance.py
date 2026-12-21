"""
Which entry (stage) of its cascade accepted what, for every finished run under a
directory.

    python scripts/show_acceptance.py runs/production/<RUN_TAG> [--shots]

Reads `summary.json` of each run directory and, when present, `acceptance.npz`
(full shots) and `unaccepted_shots.npz`. Per run it prints one row per entry:
the windows the entry saw and accepted, and for a full-shot run how many of the
shots it accepted were decoded wrong. A stream is wrong as a whole, so a stream
run has no wrong count per entry; its unaccepted windows are counted by window
position. In a relay stage's name, `_c<N>` is its cap, the BP iteration at which
the cascade reads it.

`--shots` also writes `accepted_shots.csv` into each full-shot run directory: one
row per shot the first entry rejected or that was decoded wrong, with the entry
that accepted it and whether it is wrong. Every shot not listed was accepted by
the first entry and is right.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import numpy.typing as npt

from decoder_eval.acceptance import ACCEPTANCE, Acceptance, read_acceptance
from decoder_eval.results import UNACCEPTED

SHOTS_CSV = "accepted_shots.csv"
#: the entry of a shot no entry accepted, as the record holds it
NONE = -1


def shot_table(
    record: Acceptance,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.bool_]]:
    """
    The shots a record lists, with the entry that accepted each.

    Args:
        record: A full-shot run's acceptance record.

    Returns:
        `(index, entry, is_wrong)`, ascending by index: every shot the first
        entry rejected or that was decoded wrong, the entry that accepted it
        (0 for a wrong shot the first entry accepted, -1 for none) and whether
        its prediction was wrong.

    """
    index = np.union1d(record.fallback_index, record.failed)
    entry = np.zeros(len(index), dtype=np.int64)
    at = np.searchsorted(index, record.fallback_index)
    entry[at] = record.fallback_entry
    return index, entry, np.isin(index, record.failed)


def wrong_by_entry(record: Acceptance) -> list[int]:
    """The wrong shots each entry accepted, in entry order."""
    _, entry, is_wrong = shot_table(record)
    return [int((is_wrong & (entry == e)).sum()) for e in range(len(record.entries))]


def _unaccepted_line(path: Path) -> str:
    """How many windows of a run no entry accepted, by position in the item."""
    with np.load(path, allow_pickle=False) as record:
        window, last = record["window"], int(record["num_windows"]) - 1
    first = int((window == 0).sum())
    final = int((window == last).sum()) if last > 0 else 0
    return (
        f"  unaccepted windows: {len(window)} (first {first}, last {final}, "
        f"between {len(window) - first - final})"
    )


def describe(run_dir: Path, should_write_shots: bool) -> str:
    """
    The acceptance table of one run.

    Args:
        run_dir: A run directory holding `summary.json`.
        should_write_shots: Write `SHOTS_CSV` there for a full-shot run.

    Returns:
        The table's text.

    """
    summary = json.loads((run_dir / "summary.json").read_text())
    ler = summary["ler"]
    lines = [
        f"{run_dir}: {ler['num_shots']} items of {summary['num_windows']} "
        f"window(s), {ler['block_errors']} failed"
    ]
    entries = summary["entries"]
    wrong: list[int] | None = None
    if (run_dir / ACCEPTANCE).is_file():
        record = read_acceptance(run_dir / ACCEPTANCE)
        wrong = wrong_by_entry(record)
        summary["entry_order"] = list(record.entries)
        if should_write_shots:
            index, entry, is_wrong = shot_table(record)
            names = np.array([*record.entries, "none"])[entry]
            rows = np.stack(
                [index.astype(str), names, is_wrong.astype(int).astype(str)]
            )
            text = "index,entry,wrong\n" + "".join(f"{','.join(r)}\n" for r in rows.T)
            (run_dir / SHOTS_CSV).write_text(text)
    width = max(len(name) for name in entries)
    head = f"  {'entry':<{width}} {'seen':>13} {'accepted':>13}"
    lines.append(head if wrong is None else f"{head} {'wrong':>9}")
    # a summary without `entry_order` lists its entries by name
    for position, name in enumerate(summary.get("entry_order", list(entries))):
        counts = entries[name]
        row = (
            f"  {name:<{width}} {counts['windows_seen']:>13} "
            f"{counts['windows_accepted']:>13}"
        )
        lines.append(row if wrong is None else f"{row} {wrong[position]:>9}")
    if (run_dir / UNACCEPTED).is_file():
        lines.append(_unaccepted_line(run_dir / UNACCEPTED))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("root", type=Path, help="a run directory, or one above runs")
    parser.add_argument(
        "--shots",
        action="store_true",
        help=f"write {SHOTS_CSV} into each full-shot run directory",
    )
    args = parser.parse_args()
    runs = sorted(path.parent for path in args.root.rglob("summary.json"))
    if not runs:
        raise SystemExit(f"no summary.json under {args.root}")
    for run_dir in runs:
        print(describe(run_dir, args.shots))


if __name__ == "__main__":
    main()
