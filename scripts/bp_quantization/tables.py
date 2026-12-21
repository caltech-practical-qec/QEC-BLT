"""
The study's tables as Markdown, from `score`'s JSON.

    python -m scripts.bp_quantization.tables scripts/bp_quantization/data/results.json
    python -m scripts.bp_quantization.tables <json> --ref "messages only"

Prints the blocks scored, a table of failures (each rate with X and Z pooled,
then all rates), and a table of the share of shots accepted by each read, the
reference beside each arm. `--ref` names the reference decode.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

#: The relay's reads, in iterations, in cascade order (the last stage takes
#: the first single pass with an answer at the last read's iteration count).
READS = ("20", "40", "80", "240", "480", "960", "1,920", "3,860", "one pass")


def pct(per: str) -> str:
    """Write a rate key ("0.0025") as a percentage; "all" pools the rates' shots."""
    return "all (shot-weighted)" if per == "all" else f"{100 * float(per):g}%"


def blocks(result: dict[str, Any]) -> str:
    """Say which blocks the tables count (`score.block_set`)."""
    said = result.get("blocks")
    if said is None:  # a JSON without the field
        first = result.get("first_blocks")
        said = (
            "every block of each point"
            if first is None
            else f"each point's first {first} blocks only"
        )
    return f"*Blocks scored: {said}.*"


def failures(result: dict[str, Any], ref: str = "float") -> str:
    """Give the failures table; `ref` names the reference decode in its head."""
    level = f"{100 * result.get('confidence', 0.95):g}%"
    out = [
        f"| messages | p | shots | failed, {ref} | failed, fixed point | "
        f"only fixed point / only {ref} | p-value | ratio ({level} credible) | "
        f"wrong accepts, {ref} / fixed | unaccepted, {ref} / fixed |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for arm, rows in result["arms"].items():
        for key, t in rows.items():
            if " " in key:
                continue
            r = t["ratio"]
            ratio = (
                "n/a"
                if r is None
                else f"{r['value']:.2f} ({r['low']:.2f} to {r['high']:.2f})"
            )
            out.append(
                f"| `{arm}` | {pct(key)} | {t['shots']:,} | {t['ref']['failed']} | "
                f"{t['arm']['failed']} | {t['only_arm']} / {t['only_ref']} | "
                f"{t['p']:.2g} | {ratio} | {t['ref']['wrong']} / {t['arm']['wrong']} | "
                f"{t['ref']['unaccepted']} / {t['arm']['unaccepted']} |"
            )
    return "\n".join(out)


def accepted(result: dict[str, Any], ref: str = "float") -> str:
    """Give the table of the share of shots accepted by each read."""
    n = len(result["labels"])
    head = " | ".join(READS[:n])
    out = [f"| p | messages | {head} |", "|---|---|" + "---|" * n]
    seen: set[str] = set()
    for arm, rows in result["arms"].items():
        for key, t in rows.items():
            if " " in key or key == "all":
                continue
            for side, name in (("ref", ref), ("arm", f"`{arm}`")):
                if side == "ref":
                    # the float row once per rate and set of shots
                    mark = f"{key} {t['shots']}"
                    if mark in seen:
                        continue
                    seen.add(mark)
                share = " | ".join(
                    f"{100 * x:.2f}%" for x in t[side]["accepted_by_read"]
                )
                out.append(f"| {pct(key)} | {name} | {share} |")
    return "\n".join(out)


def main() -> None:
    """Print both tables of a JSON file (`--ref NAME` names the reference)."""
    args = sys.argv[1:]
    ref = "float"
    if "--ref" in args:
        i = args.index("--ref")
        ref = args[i + 1]
        del args[i : i + 2]
    result = json.loads(Path(args[0]).read_text(encoding="utf-8"))
    print(blocks(result), "\n")
    print(failures(result, ref), "\n")
    print(accepted(result, ref))


if __name__ == "__main__":
    main()
