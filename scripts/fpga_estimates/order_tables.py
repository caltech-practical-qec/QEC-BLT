"""
The sub-layer order test's tables (`order_score`'s JSON) as Markdown.

    python -m scripts.fpga_estimates.order_tables \
        scripts/fpga_estimates/out/order_test.json

Rates are the paper's p (twice the stored rate: Pauli and loss each at the
stored rate). Three tables: each arm's share of shots accepted by each read,
its unaccepted shots and its wrong accepts; each arm against arm A at the
reads of `order_variant.KEY_READS` (the shots one arm alone has accepted by
then, the exact test, the difference of the shares); and the wrong accepts
by the last read against arm A.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def rate(key: str) -> str:
    """Name a row: the paper's p of a stored rate, or "all"."""
    return "all" if key == "all" else f"{200 * float(key):g}%"


def interval(d: dict[str, float] | None, scale: float = 1.0, digits: int = 2) -> str:
    """Write a value with its interval, "n/a" for None."""
    if d is None:
        return "n/a"
    v, lo, hi = (scale * d[k] for k in ("value", "low", "high"))
    return f"{v:+.{digits}f} ({lo:+.{digits}f} to {hi:+.{digits}f})"


def markdown(result: dict[str, Any]) -> str:
    """Write `order_score`'s tables as Markdown."""
    ref, reads = result["ref"], result["reads"]
    arms = result["arms"]
    rows = {k: v for k, v in result["rows"].items() if " " not in k}
    out = [f"*Blocks scored: {result['blocks']}.*", ""]
    head = ["p", "arm", "shots", *[f"{r:,}" for r in reads], "unaccepted", "wrong"]
    out += [
        "Accepted by each read (share of the shots, %; a read by its iterations), "
        "unaccepted by the last, and wrong accepts:",
        "",
        "| " + " | ".join(head) + " |",
        "|" + "---|" * len(head),
    ]
    for key, row in rows.items():
        for x, s in row["arms"].items():
            shares = [f"{100 * v:.2f}" for v in s["accepted_by_read"]]
            cells = [rate(key), f"{x} {arms[x]['name']}", f"{row['shots']:,}", *shares]
            cells += [f"{s['unaccepted']:,}", f"{s['wrong']:,}"]
            out.append("| " + " | ".join(cells) + " |")
    key_reads = [reads.index(r) for r in result["key_reads"]]
    head = ["p", "arm"]
    for i in key_reads:
        head += [
            f"by {reads[i]}: only arm / only {ref}",
            "p",
            f"arm less {ref}, points",
        ]
    out += [
        "",
        f"Each arm against {ref} on the same shots, accepted by the "
        f"{' and '.join(f'{reads[i]:,}' for i in key_reads)} reads "
        f"(the difference with its {result['confidence']:.0%} credible interval):",
        "",
        "| " + " | ".join(head) + " |",
        "|" + "---|" * len(head),
    ]
    for key, row in rows.items():
        for x, against in row["against"].items():
            cells = [rate(key), f"{x} {arms[x]['name']}"]
            for i in key_reads:
                c = against["accepted"][i]
                cells += [
                    f"{c['only_arm']:,} / {c['only_ref']:,}",
                    f"{c['p']:.3g}",
                    interval(c["diff"], scale=100.0),
                ]
            out.append("| " + " | ".join(cells) + " |")
    head = ["p", "arm", f"wrong: arm / {ref}", f"only arm / only {ref}", "p", "ratio"]
    out += [
        "",
        f"Wrong accepts by the last read ({reads[-1]:,}), each arm against {ref} "
        f"on the same shots (the ratio with its {result['confidence']:.0%} "
        "credible interval):",
        "",
        "| " + " | ".join(head) + " |",
        "|" + "---|" * len(head),
    ]
    for key, row in rows.items():
        for x, against in row["against"].items():
            c = against["wrong"][-1]
            r = c["ratio"]
            ratio = (
                "n/a"
                if r is None
                else f"{r['value']:.2f} ({r['low']:.2f} to {r['high']:.2f})"
            )
            cells = [
                rate(key),
                f"{x} {arms[x]['name']}",
                f"{row['arms'][x]['wrong']:,} / {row['arms'][ref]['wrong']:,}",
                f"{c['only_arm']:,} / {c['only_ref']:,}",
                f"{c['p']:.3g}",
                ratio,
            ]
            out.append("| " + " | ".join(cells) + " |")
    made = []
    for x, a in arms.items():
        m = a["made_by"]
        commit = (m.get("commit") or "unknown")[:8]
        state = "dirty" if m.get("dirty") else "clean"
        digest = (m.get("decoder_digest") or "unknown")[:12]
        made.append(f"{x} at `{commit}` (`src/` {state}, digest `{digest}`)")
    out += ["", f"*Source: `order_score.py`; records: {'; '.join(made)}.*"]
    return "\n".join(out) + "\n"


def main() -> None:
    """Print the tables of a JSON written by `order_score`."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("json", type=Path)
    a = ap.parse_args()
    print(markdown(json.loads(a.json.read_text(encoding="utf-8"))), end="")


if __name__ == "__main__":
    main()
