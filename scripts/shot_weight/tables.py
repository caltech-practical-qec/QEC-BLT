"""
The tables that `figures` writes, read back and checked against one another.

`read` joins `bins.json`, `stages.json` and `atoms.json` of one folder into one
entry per memory and bin; `read_rates` reads `bin_rates.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def read_json(path: Path) -> dict[str, Any]:
    """Give the JSON object in the file `path`."""
    with path.open(encoding="utf-8") as f:
        out: dict[str, Any] = json.load(f)
    return out


def read(data: Path) -> tuple[list[str], dict[str, str], list[dict[str, Any]]]:
    """
    Read the three tables of a folder (`bins.json`, `stages.json`,
    `atoms.json`) into one entry per memory and bin.

    Returns:
        The cascade's stages in order, the tables' settings by label, and per
        memory and bin: its shots and mean p, the ML decoder's wrong shots
        (`ml_failures`), each stage's accepts and wrong accepts among all
        shots and among those the ML decoder is not sure of, the wrong shots
        with the first k stages and the ML decoder behind them
        (`then_ml_failures[k]`) and ahead of them too (`ml_first_failures[k]`),
        and the bin's halves by atoms lost (`by_atoms`).

    Raises:
        ValueError: If the tables hold different bins, `stages.json` misses a
            cut, or any count does not add up across the tables.

    """
    bins, stages, atoms = (
        read_json(data / f"{t}.json") for t in ("bins", "stages", "atoms")
    )
    settings = {item["label"]: item["value"] for item in bins["meta"]}
    names = [name.strip() for name in settings["Its stages, in order"].split(",")]
    cuts: dict[tuple[str, int], dict[int, dict[str, Any]]] = {}
    for row in stages["rows"]:
        cuts.setdefault((row["memory"], row["bin"]), {})[row["k"]] = row
    halves: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for row in atoms["rows"]:
        halves.setdefault((row["memory"], row["bin"]), []).append(row)
    keys = [(row["memory"], row["bin"]) for row in bins["rows"]]
    if not set(keys) == set(cuts) == set(halves) or len(set(keys)) != len(keys):
        raise ValueError("bins.json, stages.json and atoms.json hold different bins")
    n_st = len(names)
    entries = []
    for row in bins["rows"]:
        key = (row["memory"], row["bin"])
        where = f"{row['memory']} bin {row['bin']}"
        per = cuts[key]
        if (
            sorted(per) != list(range(n_st + 1))
            or [per[k]["stage"] for k in range(1, n_st + 1)] != names
        ):
            raise ValueError(f"{where}: stages.json does not hold the {n_st} stages")
        stage = [per[k] for k in range(1, n_st + 1)]
        accepts = [s["accepts"] for s in stage]
        wrong = [s["wrong_accepts"] for s in stage]
        after = [s["accepts_after_ml"] for s in stage]
        wrong_after = [s["wrong_accepts_after_ml"] for s in stage]
        then_ml = [per[k]["then_ml_n"] for k in range(n_st + 1)]
        ml_first = [per[k]["ml_first_n"] for k in range(n_st + 1)]
        unaccepted = row["shots"] - sum(accepts)
        stated = (
            row["unaccepted"], row["wrong_accepts"], row["bp_n"], row["bp_ml_n"],
            row["ml_n"], row["ml_n"], row["ml_bp_ml_n"],
        )  # fmt: skip
        given = (
            unaccepted, sum(wrong), sum(wrong) + unaccepted, then_ml[-1],
            then_ml[0], ml_first[0], ml_first[-1],
        )  # fmt: skip
        if stated != given:
            raise ValueError(f"{where}: bins.json and stages.json disagree")
        # every cut: the cascade alone fails on its wrong accepts and the shots
        # it leaves; the ML decoder behind it on its wrong accepts and at most
        # the shots it leaves, and no more than the ML decoder alone
        for k in range(n_st + 1):
            left = row["shots"] - sum(accepts[:k])
            behind = then_ml[k] - sum(wrong[:k])
            if per[k]["alone_n"] != sum(wrong[:k]) + left or not (
                0 <= behind <= min(left, then_ml[0])
            ):
                raise ValueError(f"{where}: stages.json's cut {k} does not add up")
        # behind the ML decoder a stage sees fewer shots, and the shots no
        # stage accepts are the ML decoder's again
        for k in range(n_st + 1):
            left = row["shots"] - row["ml_sure"] - sum(after[:k])
            ml_wrong = ml_first[k] - row["ml_sure_wrong"] - sum(wrong_after[:k])
            if any(a > b for a, b in zip(after, accepts)) or not 0 <= ml_wrong <= left:
                raise ValueError(
                    f"{where}: the counts behind the ML decoder do not add up"
                )
        split = halves[key]
        totals = {
            "shots": row["shots"], "ml_n": row["ml_n"], "bp_ml_n": row["bp_ml_n"],
            "ml_bp_ml_n": row["ml_bp_ml_n"], "wrong_accepts": row["wrong_accepts"],
            "unaccepted": row["unaccepted"],
        }  # fmt: skip
        if [h["half"] for h in split] != ["fewer", "more"] or any(
            sum(h[k] for h in split) != v for k, v in totals.items()
        ):
            raise ValueError(f"{where}: the halves by atoms lost do not add up")
        entries.append(
            {
                "memory": row["memory"], "bin": row["bin"], "p": row["p"],
                "shots": row["shots"], "ml_failures": row["ml_n"],
                "accepts": accepts, "wrong_accepts": wrong,
                "then_ml_failures": then_ml, "ml_sure": row["ml_sure"],
                "ml_sure_wrong": row["ml_sure_wrong"], "accepts_after_ml": after,
                "wrong_accepts_after_ml": wrong_after, "ml_first_failures": ml_first,
                "by_atoms": [
                    {"shots": h["shots"], "mean_atoms": h["atoms"],
                     "ml_failures": h["ml_n"], "then_ml_failures": h["bp_ml_n"]}
                    for h in split
                ],
            }
        )  # fmt: skip
    return names, settings, entries


def read_rates(
    data: Path,
) -> tuple[dict[int, float], dict[tuple[str, int], dict[int, int]]]:
    """
    Read a folder's combined bins by the rate their shots were drawn at.

    Args:
        data: the tables' folder (`bin_rates.json`, `bins.json`).

    Returns:
        The rates drawn by the lowest weight of their bin, in order; and per
        memory and combined bin, its shots by that lowest weight.

    Raises:
        ValueError: If the two tables do not hold the same bins, or a bin's
            shots by rate do not add up to its shots in `bins.json`.

    """
    bins, mix = (read_json(data / f"{t}.json") for t in ("bins", "bin_rates"))
    shots = {(row["memory"], row["bin"]): row["shots"] for row in bins["rows"]}
    split = {
        (row["memory"], row["bin"]): {x["bin"]: x["shots"] for x in row["rates"]}
        for row in mix["rows"]
    }
    if set(split) != set(shots) or len(split) != len(mix["rows"]):
        raise ValueError("bins.json and bin_rates.json hold different bins")
    for row in mix["rows"]:
        key = (row["memory"], row["bin"])
        if not row["shots"] == sum(split[key].values()) == shots[key]:
            raise ValueError(
                f"{key[0]} bin {key[1]}: its shots by rate are not bins.json's"
            )
    found = {x["bin"]: x["p"] for row in mix["rows"] for x in row["rates"]}
    return dict(sorted(found.items())), split
