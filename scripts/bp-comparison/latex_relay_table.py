"""
The relay comparison as a LaTeX table, from `relay_tune.py --csv`'s CSV.

One table per circuit: a row per LER ceiling, a column per decoder. A cell is
the most converged of the decoder's picks over its budgets: its convergence (%)
over its LER in parentheses, each with error bars to the ends of its 95% Wilson
interval. A cell with no pick is a dash; a row of dashes is left out, and a
circuit's rows end where they stop changing.

    python scripts/bp-comparison/latex_relay_table.py \
        --csv runs/bp_relay_grid3/comparison_100k.csv \
        --out runs/bp_relay_grid3/comparison_100k_table.txt

The tables need no package beyond LaTeX's own.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

CIRCUITS = {
    "memory": "the standard syndrome extraction (memory) circuit",
    "onebit4": "the one-bit teleportation (onebit4) circuit",
}
DECODERS = {"loss": "Loss BP", "ladder": "Ladder BP", "lossless": "Lossless BP"}


def columns(header: list[str]) -> list[tuple[str, int, str]]:
    """The CSV's (circuit, budget, decoder) column groups, in its order."""
    out = []
    for key in header:
        if key.endswith("_config"):
            circuit, budget, decoder, _ = key.split("_")
            out.append((circuit, int(budget), decoder))
    return out


def mantissa_exponent(x: float) -> tuple[float, int]:
    """`x` as a mantissa in [1, 10) and a power of ten."""
    e = math.floor(math.log10(x))
    return round(x / 10**e, 6), e


def best(row: dict[str, str], groups: list[tuple[str, int]]) -> tuple[str, int] | None:
    """
    Of (column group, budget)s, the one whose pick is the most converged (the
    smaller budget on a tie); None if none has a pick.
    """
    picked = [(g, b) for g, b in groups if row[f"{g}_config"]]
    if not picked:
        return None
    return max(picked, key=lambda gb: (float(row[f"{gb[0]}_convergence"]), -gb[1]))


def cell(row: dict[str, str], group: str) -> str:
    """One pick: its convergence (%) and its LER, each with stacked error bars."""
    c, c_minus, c_plus = (
        100 * float(row[f"{group}_{k}"])
        for k in ("convergence", "convergence_minus", "convergence_plus")
    )
    ler, l_minus, l_plus = (
        float(row[f"{group}_{k}"]) for k in ("ler", "ler_minus", "ler_plus")
    )
    # scaled by the LER's power of ten, or its upper end's when the LER is 0
    e = math.floor(math.log10(ler if ler > 0 else l_plus))
    s = 10.0**e
    # the struts keep the two lines off the rules above and below
    return (
        r"\begin{tabular}{@{}c@{}}"
        rf"\rule{{0pt}}{{3ex}}${c:.2f}^{{+{c_plus:.2f}}}_{{-{c_minus:.2f}}}$ \\ "
        rf"$({ler / s:.1f}^{{+{l_plus / s:.1f}}}_{{-{l_minus / s:.1f}}}"
        rf"\times10^{{{e}}})$\rule[-1.5ex]{{0pt}}{{0pt}}"
        r"\end{tabular}"
    )


def decoder_groups(
    groups: list[tuple[str, int, str]], circuit: str
) -> dict[str, list[tuple[str, int]]]:
    """Per decoder of `circuit`, its (column group, budget)s."""
    decoders = list(dict.fromkeys(d for c, _, d in groups if c == circuit))
    return {
        d: [(f"{circuit}_{b}_{d}", b) for c, b, dd in groups if (c, dd) == (circuit, d)]
        for d in decoders
    }


def circuit_table(
    rows: list[dict[str, str]], circuit: str, groups: list[tuple[str, int, str]]
) -> str:
    """One circuit's table: a column per decoder."""
    budgets = decoder_groups(groups, circuit)
    decoders = list(budgets)
    head = " & ".join(DECODERS.get(d, d) for d in decoders)
    lines = [
        r"\begin{table}",
        r"\centering",
        rf"\begin{{tabular}}{{|l|{'c|' * len(decoders)}}}",
        r"\hline",
        rf"LER ceiling & {head} \\",
        r"\hline",
    ]
    body = []
    for row in rows:
        ceiling = float(row["ler_ceiling"])
        picks = [best(row, budgets[d]) for d in decoders]
        cells = ["--" if p is None else cell(row, p[0]) for p in picks]
        if all(x == "--" for x in cells):
            continue
        m, e = mantissa_exponent(ceiling)
        body.append((rf"$\le {m:g}\times10^{{{e}}}$", cells))
    # the CSV's rows run until every circuit has settled; past this circuit's
    # settling each row repeats the one before
    while len(body) > 1 and body[-1][1] == body[-2][1]:
        body.pop()
    for label, cells in body:
        lines.append(f"{label} & " + " & ".join(cells) + r" \\ \hline")
    lines += [r"\end{tabular}", caption(circuit), r"\end{table}"]
    return "\n".join(lines)


def caption(circuit: str) -> str:
    """A circuit table's caption."""
    return (
        rf"\caption{{Vanilla relay BP on {CIRCUITS.get(circuit, circuit)}: at "
        r"each LER ceiling, per decoder, the most converged configuration whose "
        r"LER's 95\% upper bound is under it, at the best of 100, 200 and 300 "
        r"iterations. Each cell: converged shots (\%); below, in parentheses, "
        r"the LER (wrong / converged shots), with error bars to the ends of "
        r"their 95\% Wilson intervals.}"
    )


def tables(rows: list[dict[str, str]], header: list[str]) -> str:
    """A table per circuit."""
    groups = columns(header)
    circuits = list(dict.fromkeys(c for c, _, _ in groups))
    return "\n\n".join(circuit_table(rows, c, groups) for c in circuits)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    with args.csv.open(newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        header = list(reader.fieldnames or [])
    args.out.write_text(tables(rows, header) + "\n")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
