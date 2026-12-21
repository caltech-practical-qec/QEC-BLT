"""
Latency of a batch-1 run: the cascade with every `batch_size` 1 and `prefetch=0`, so
each launch is one window at one entry and its seconds are that window's decode.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import numpy.typing as npt

from decoder_eval.results import RankResult

__all__ = ["summarize"]

Stats = dict[str, float | int | None]
_QUANTILES = {"median": 50.0, "p90": 90.0, "p99": 99.0}


def _stats(seconds: list[float]) -> Stats:
    """Count, median, p90, p99 and max; None for each but the count when empty."""
    if not seconds:
        return {"count": 0, **dict.fromkeys(_QUANTILES, None), "max": None}
    values = np.asarray(seconds, dtype=np.float64)
    out: Stats = {"count": len(values)}
    for name, q in _QUANTILES.items():
        out[name] = float(np.percentile(values, q))
    out["max"] = float(values.max())
    return out


def _windows(launches: npt.NDArray[np.void]) -> tuple[list[float], int]:
    """Per window, the seconds summed over the entries it visited; windows dropped."""
    total: dict[tuple[int, int], float] = defaultdict(float)
    cold: set[tuple[int, int]] = set()
    for launch in launches:
        key = (int(launch["index"]), int(launch["window"]))
        total[key] += float(launch["seconds"])
        if launch["cold"]:
            cold.add(key)
    return [s for key, s in sorted(total.items()) if key not in cold], len(cold)


def summarize(result: RankResult, warmup_streams: int) -> dict[str, object]:
    """
    Latency statistics of a batch-1 run from the decoders' own seconds.

    Cold launches (their seconds hold no load, but the decode after a load is
    atypical) and every launch of the first `warmup_streams` streams (compilation,
    graph capture) are left out; a window with a cold launch is left out of the
    per-window sums.

    Args:
        result: A rank's result of a run at batch size 1.
        warmup_streams: Leading streams of `result.index` to leave out.

    Returns:
        `entries`: per entry name and window kind, count, median, p90, p99 and max
        of the seconds per launch; `windows`: the same of the seconds per window,
        summed over the entries it visited; `excluded`: the cold launches, the warm
        launches of the warmup streams, and the windows left out for a cold launch.

    Raises:
        ValueError: When a launch is wider than one row.

    """
    launches = result.launches
    if (launches["width"] != 1).any():
        raise ValueError("a latency summary needs a batch-1 run (every batch_size 1)")
    warm = np.isin(launches["index"], result.index[:warmup_streams])
    kept = launches[~warm]
    per_window, dropped = _windows(kept)
    timed = kept[~kept["cold"]]
    seconds: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for launch in timed:
        name = result.entries[int(launch["entry"])]
        seconds[name][str(launch["kind"])].append(float(launch["seconds"]))
    return {
        "entries": {
            name: {kind: _stats(values) for kind, values in sorted(kinds.items())}
            for name, kinds in sorted(seconds.items())
        },
        "windows": _stats(per_window),
        "excluded": {
            "cold_launches": int(launches["cold"].sum()),
            "warmup_launches": int((warm & ~launches["cold"]).sum()),
            "windows": dropped,
        },
    }
