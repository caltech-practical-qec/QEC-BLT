"""
The numbers behind the paper's text on decoder performance by shot weight
(appendix "Decoder Performance by Shot Weight"), each block under the sentences
it backs.

    python -m scripts.shot_weight.text_numbers --out \
        scripts/shot_weight/loss_combined/data/text_numbers.txt

Reads only the committed tables: `loss_combined/data/` (the X+Z rows of the
figure's combined bins, through `tables`) and `loss/data/` (the halves by atoms
lost at one Pauli weight, the price of a lost atom, the rates drawn). The
paper's p is twice the study's: the paper puts every Pauli and loss channel at
p/2, the study at p. Standard library only.
"""

from __future__ import annotations

import argparse
import math
import statistics
from pathlib import Path
from typing import Any

from scripts.shot_weight import tables

HERE = Path(__file__).resolve().parent
#: The committed output.
OUT = HERE / "loss_combined" / "data" / "text_numbers.txt"
#: The paper's latency budgets, by the last read point they keep. A read at n
#: iterations ends at n x 2,064 ns in the FPGA latency model; the 7.97 ms
#: budget keeps every read, including the last ("one pass").
CAPS = {
    "0.50": "LR2of9_c240",
    "0.99": "LR2of9_c480",
    "1.98": "LR2of9_c960",
    "3.96": "LR2of9_c1920",
    "7.97": "R1of9_c3860",
}
#: The combined bins of the paper's figure, by their lowest combined weight.
FIGURE_BINS = (50, 105)
#: The groups of combined bins the paper compares ML + BP + ML with BP + ML in.
GROUPS = {"50-65": (50, 65), "70-105": (70, 105), "50-105": (50, 105)}
#: The decoders whose price of a lost atom the paper quotes (`atom_cost.json`).
COST_DECODERS = ("ml", "bp", "bp_ml")
#: 95% two-sided normal quantile, for the Wilson intervals the figure draws.
Z95 = statistics.NormalDist().inv_cdf(0.975)
#: A rate counts among those a combined bin holds from this share of its shots.
MIX_SHARE = 0.10


def cap_cuts(names: list[str]) -> dict[str, int]:
    """
    Give the stages each latency limit of `CAPS` keeps, by the limit.

    Raises:
        ValueError: If the cascade lacks a read of `CAPS`, or the longest limit
            does not keep every stage.

    """
    caps = {c: names.index(stage) + 1 for c, stage in CAPS.items()}
    if caps["7.97"] != len(names):
        raise ValueError("the longest latency limit must keep every stage")
    return caps


def wilson(failures: int, shots: int) -> tuple[float, float]:
    """Give the 95% Wilson interval of `failures` out of `shots`."""
    z2 = Z95 * Z95
    center = (failures + z2 / 2) / (shots + z2)
    half = Z95 * math.sqrt(failures * (shots - failures) / shots + z2 / 4)
    return center - half / (shots + z2), center + half / (shots + z2)


def _quote(*sentences: str) -> list[str]:
    return [f'# backs: "{s}"' for s in sentences]


def figure_blocks(
    names: list[str], settings: dict[str, str], bins: list[dict[str, Any]]
) -> list[str]:
    """
    Give the blocks of the combined bins of the paper's figure.

    Args:
        names: the cascade's stages, in order.
        settings: the tables' settings by label.
        bins: the X+Z entries of `tables.read` of the figure's bins.

    Returns:
        The lines: the bins' rates and failure rates under each latency
        limit, where the cascade accepts and what the wrong shots are, ML +
        BP + ML against BP + ML, and the halves by atoms lost.

    """
    caps = cap_cuts(names)
    k_short, k_all = caps["0.50"], caps["7.97"]
    out = [
        "# cap c: the share of shots BPn+ML gets wrong, BP capped at c ms (the reads",
        "# within c ms keep their accepts, the ML decoder answers every other shot).",
        *_quote(
            "The mean rate of a bin rises from 0.34% at combined weight 50 to 0.71% "
            "at 105",
            "Lost atoms make up close to half of the combined weight",
        ),
        "#   (mean p, the paper's p being twice it; atoms)",
        *_quote(
            "at the heaviest, BP capped at 0.50 ms gives 13 times the block error "
            "rate of BP capped at 7.97 ms",
        ),
        "#   (cap0.50/cap7.97)",
        *_quote(
            "Alone it fails 4 to 27 times as often as BP8+ML, and more often than "
            "BPn+ML at every latency budget",
        ),
        "#   (MLalone/cap7.97; ML alone against every cap)",
        f"stages: {names} | cascade {settings['BP cascade']} | ML "
        f"{settings['ML decoder']}",
        "bin  shots     mean p   atoms  ML alone  "
        + "  ".join(f"cap {c}" for c in caps)
        + "  cap0.50/cap7.97  MLalone/cap7.97",
    ]
    for b in bins:
        n, t = b["shots"], b["then_ml_failures"]
        atoms = sum(h["mean_atoms"] * h["shots"] for h in b["by_atoms"]) / n
        out.append(
            f"{b['bin']:>3} {n:>7} {100 * b['p']:.3f}% {atoms:6.1f}  "
            f"{b['ml_failures'] / n:.2e}  "
            + "  ".join(f"{t[k] / n:.2e}" for k in caps.values())
            + f"  {t[k_short] / t[k_all]:6.1f}  {b['ml_failures'] / t[k_all]:6.1f}"
        )
    out += [
        "",
        *_quote(
            "By 0.50 ms BP accepts nearly every shot of the lightest combined weight, "
            "but fewer than half of the heaviest, and there the ML decoder fails on "
            "half of the shots that BP does not accept",
            "Up to combined weight 80, at least 95% of the wrong shots of BP8+ML are "
            "shots that BP accepted with the wrong answer",
            "At the heaviest combined weight, by contrast, the failures of the ML "
            "decoder on the shots that BP does not accept are almost half of the "
            "wrong shots",
            "nearly all of the light shots, and a third of the heaviest",
        ),
        "where BP accepts, and what the wrong shots of BP + ML (cap 7.97 ms) are",
    ]
    for b in bins:
        n, a, w = b["shots"], b["accepts"], b["wrong_accepts"]
        t9 = b["then_ml_failures"][k_all]
        by_short = sum(a[:k_short])
        handed = n - by_short
        ml_wrong_handed = b["then_ml_failures"][k_short] - sum(w[:k_short])
        out.append(
            f"{b['bin']:>3} accepted by 0.50 ms {100 * by_short / n:5.1f}%; ML wrong "
            f"on {100 * ml_wrong_handed / handed:5.1f}% of the shots BP hands it at "
            f"cap 0.50 ms | wrong shots {t9}: BP wrong accepts {sum(w)} "
            f"({100 * sum(w) / t9:.1f}%), one pass {w[-1]}, ML after BP "
            f"{t9 - sum(w)} ({100 * (t9 - sum(w)) / t9:.1f}%) | no read accepts "
            f"{100 * (n - sum(a)) / n:.2f}% | ML sure {100 * b['ml_sure'] / n:.1f}%"
        )
    out += [
        "",
        *_quote(
            "BLT-8 then has 2.4% more wrong shots than BP8+ML at combined weights 70 "
            "to 105, which exceeds a conservative paired 95% interval",
            "At combined weights 50 to 65 the two differ by less than their interval",
            "on which it errs more often than BP at heavy weights",
        ),
        "#   (diff +- a paired 95% half-width, wider than McNemar's: the orders differ",
        "#   only on the shots the ML decoder is sure of, by its wrong answers and the",
        "#   cascade's wrong accepts there, so 1.96 sqrt(their sum))",
        "ML + BP + ML against BP + ML, same shots (cap 7.97 ms)",
    ]
    for b in bins:
        t9, f9 = b["then_ml_failures"][k_all], b["ml_first_failures"][k_all]
        was = sum(b["wrong_accepts"]) - sum(b["wrong_accepts_after_ml"])
        half = 1.96 * math.sqrt(b["ml_sure_wrong"] + was)
        out.append(
            f"{b['bin']:>3} BP+ML {t9:>5} ML first {f9:>5} diff {f9 - t9:>+4} +- "
            f"{half:5.1f} | on the sure shots: ML wrong {b['ml_sure_wrong']}, BP "
            f"wrong accepts {was}"
        )
    for name, (lo, hi) in GROUPS.items():
        g = [b for b in bins if lo <= b["bin"] <= hi]
        t9 = sum(b["then_ml_failures"][k_all] for b in g)
        f9 = sum(b["ml_first_failures"][k_all] for b in g)
        sure_wrong = sum(b["ml_sure_wrong"] for b in g)
        was = sum(sum(b["wrong_accepts"]) - sum(b["wrong_accepts_after_ml"]) for b in g)
        out.append(
            f"{name}: BP+ML {t9}, ML first {f9}, diff {f9 - t9:+d} +- "
            f"{1.96 * math.sqrt(sure_wrong + was):.1f} ({100 * (f9 / t9 - 1):+.1f}%); "
            f"on the sure shots ML wrong {sure_wrong}, BP wrong accepts {was}"
        )
    out += [
        "",
        *_quote(
            "at combined weight 100 the ML-only decoder fails on 29.3% of the half "
            "of the shots that lost fewer atoms, and on 30.8% of the other half",
        ),
        "the halves of a bin by atoms lost (fewer / more): failure rates",
    ]
    for b in bins:
        f, m = b["by_atoms"]
        rf, rm = f["ml_failures"] / f["shots"], m["ml_failures"] / m["shots"]
        out.append(
            f"{b['bin']:>3} atoms {f['mean_atoms']:.1f} / {m['mean_atoms']:.1f}: ML "
            f"alone {rf:.2e} / {rm:.2e} (ratio {rm / rf:.2f}); BP+ML "
            f"{f['then_ml_failures']} / {m['then_ml_failures']} wrong"
        )
    return out


def pauli_blocks(
    loss: Path, caps: dict[str, int], figure: list[dict[str, Any]]
) -> list[str]:
    """
    Give the blocks read off the bins of five Pauli weights and the error bars
    of the figure's lightest bin.

    Args:
        loss: the Pauli-weight tables' folder (`atoms.json`, `atom_cost.json`,
            `bins.json`).
        caps: the stages each latency limit keeps (`cap_cuts`).
        figure: the X+Z entries of `tables.read` of the figure's bins.

    Returns:
        The lines: the halves by atoms lost at one Pauli weight, the price of
        a lost atom, the rates drawn, and the latency limits at combined
        weight 50 with their 95% Wilson intervals.

    """
    halves: dict[int, dict[str, dict[str, Any]]] = {}
    for row in tables.read_json(loss / "atoms.json")["rows"]:
        if row["memory"] == "X+Z":
            halves.setdefault(row["bin"], {})[row["half"]] = row
    out = [
        "",
        *_quote(
            "the ML-only decoder fails up to 3.2 times as often on the half that "
            "lost more atoms",
        ),
        "the halves of a Pauli-weight bin by atoms lost (fewer / more), loss/data/"
        "atoms.json: ML alone",
    ]
    ratios = {}
    for lo, h in sorted(halves.items()):
        f, m = h["fewer"], h["more"]
        rf, rm = f["ml_n"] / f["shots"], m["ml_n"] / m["shots"]
        ratio = f"{rm / rf:.2f}" if f["ml_n"] else "-"
        if f["ml_n"]:
            ratios[lo] = rm / rf
        out.append(
            f"{lo:>3} to {lo + 4} atoms {f['atoms']:.1f} / {m['atoms']:.1f}: wrong "
            f"{f['ml_n']} of {f['shots']} / {m['ml_n']} of {m['shots']} "
            f"({rf:.2e} / {rm:.2e}, ratio {ratio})"
        )
    top = max(ratios, key=lambda lo: ratios[lo])
    out.append(f"largest ratio {ratios[top]:.2f}, at weights {top} to {top + 4}")
    cost = {
        r["decoder"]: r
        for r in tables.read_json(loss / "atom_cost.json")["rows"]
        if r["memory"] == "X+Z"
    }
    out += [
        "",
        *_quote(
            "We find a price of 0.51 +- 0.01 Pauli error mechanisms for the ML-only "
            "decoder, 0.44 +- 0.02 for the BP decoder alone, and 0.44 +- 0.02 for "
            "BP8+ML",
        ),
        "the price of a lost atom in Pauli mechanisms, loss/data/atom_cost.json, X+Z",
    ]
    for name in COST_DECODERS:
        r = cost[name]
        out.append(
            f"{name}: {r['atom_cost']:.3f} +- {r['atom_cost_se']:.3f} (bins "
            f"{r['bins'][0]} to {r['bins'][-1] + 4}, {r['shots']} shots, "
            f"{r['failures']} failures)"
        )
    rates = {
        r["bin"]: r["p"]
        for r in tables.read_json(loss / "bins.json")["rows"]
        if r["memory"] == "X+Z"
    }
    out += [
        "",
        *_quote(
            "we sample at ten physical error rates, from p = 0.18% to 0.75%. Each "
            "rate serves one range of five weights between 15 and 64",
        ),
        "the rate each bin of five Pauli weights is drawn at, loss/data/bins.json "
        "(the paper's p twice it)",
    ]
    out += [
        f"{lo:>3} to {lo + 4}: p {100 * p:.4f}%, the paper's p {200 * p:.3f}%"
        for lo, p in sorted(rates.items())
    ]
    b50 = next(b for b in figure if b["bin"] == FIGURE_BINS[0])
    out += [
        "",
        *_quote(
            "At the lightest combined weight the five budgets agree within their "
            "error bars",
        ),
        "#   (the figure's error bars: 95% Wilson intervals)",
        f"the latency limits at combined weight {b50['bin']}, {b50['shots']} shots",
    ]
    bounds = []
    for c, k in caps.items():
        wrong = b50["then_ml_failures"][k]
        lo_, hi_ = wilson(wrong, b50["shots"])
        bounds.append((lo_, hi_))
        out.append(f"cap {c}: wrong {wrong}, 95% interval {lo_:.2e} to {hi_:.2e}")
    low, high = max(b[0] for b in bounds), min(b[1] for b in bounds)
    out.append(
        f"largest lower end {low:.2e}, smallest upper end {high:.2e}: "
        + ("every two intervals overlap" if low < high else "not every two overlap")
    )
    return out


def mix_blocks(data: Path) -> list[str]:
    """
    Give the block of the rates the combined bins of the paper's figure mix.

    Args:
        data: the combined tables' folder (`bin_rates.json`, `bins.json`).

    Returns:
        The lines: per X+Z bin its shots from each rate drawn, the rates with
        `MIX_SHARE` or more of them and the shares of the top three; per rate
        the bins it holds that share of; per memory the count of such rates.

    """
    rates, split = tables.read_rates(data)
    lo, hi = FIGURE_BINS
    order = {w: i for i, w in enumerate(rates)}
    held = {
        key: sorted(w for w, k in by.items() if k >= MIX_SHARE * sum(by.values()))
        for key, by in sorted(split.items())
        if lo <= key[1] <= hi
    }
    pct = f"{100 * MIX_SHARE:g}%"
    pooled = [(b, split["X+Z", b]) for m, b in held if m == "X+Z"]
    out = [
        "",
        *_quote(
            "Since the number of lost atoms varies from shot to shot, the shots of "
            "one rate spread over several bins, and each bin holds shots of two or "
            "three neighboring rates",
        ),
        "#   (a rate: the p at which a bin of five Pauli weights was drawn,",
        "#   loss/data/bins.json; a combined bin takes the same rounds from every rate",
        f"#   with a shot in it. Neighboring: the rates with {pct} or more of a bin's",
        "#   shots are consecutive bins of five Pauli weights)",
        "the shots of a combined bin by the rate they were drawn at, X+Z, "
        "loss_combined/data/bin_rates.json",
        "Pauli weights " + "".join(f"{w:>5}-{w + 4}" for w in rates),
        "paper's p     " + "".join(f"{200 * p:7.3f}%" for p in rates.values()),
    ]
    out += [
        f"{b:>3}  {sum(by.values()):>7}  "
        + "".join(f"{by.get(w, 0):>8}" for w in rates)
        for b, by in pooled
    ]
    for b, by in pooled:
        keep, n = held["X+Z", b], sum(by.values())
        top = sorted(by.values(), reverse=True)[:3]
        near = all(order[v] - order[u] == 1 for u, v in zip(keep, keep[1:]))
        out.append(
            f"{b:>3} rates with a shot {len(by)}, with {pct} or more {len(keep)} ("
            + " ".join(f"{w}-{w + 4}" for w in keep)
            + f", {'neighboring' if near else 'not neighboring'}); top three "
            + " ".join(f"{100 * k / n:.1f}%" for k in top)
            + f" ({100 * sum(top) / n:.1f}%)"
        )
    out.append(
        f"the combined bins in which a rate holds {pct} or more of the shots, X+Z"
    )
    for w in rates:
        mine = [str(b) for b, _ in pooled if w in held["X+Z", b]]
        if mine:
            out.append(f"{w:>3}-{w + 4}: " + " ".join(mine))
    counts = [
        f"{m} " + " ".join(str(len(k)) for (mm, _), k in held.items() if mm == m)
        for m in ("Z", "X", "X+Z")
    ]
    out.append(
        f"rates with {pct} or more of a bin's shots, bins {lo} to {hi}: "
        + " | ".join(counts)
    )
    return out


def lines(folder: Path = HERE) -> list[str]:
    """
    Give the output, line by line.

    Args:
        folder: the study's folder (`loss_combined/data/`, `loss/data/`).

    Returns:
        The lines `main` prints.

    """
    names, settings, entries = tables.read(folder / "loss_combined" / "data")
    lo, hi = FIGURE_BINS
    figure = [e for e in entries if e["memory"] == "X+Z" and lo <= e["bin"] <= hi]
    return [
        "# The numbers of the paper's appendix Decoder Performance by Shot",
        "# Weight (app:shot-weight), each block under the sentences it backs. Made by",
        "# python -m scripts.shot_weight.text_numbers from the tables of",
        "# loss_combined/data/ (both memories, combined weights 50 to 109) and",
        "# loss/data/. The paper's p is twice the study's p: the paper puts every",
        "# Pauli and loss channel at p/2, the study at p.",
        *figure_blocks(names, settings, figure),
        *pauli_blocks(folder / "loss" / "data", cap_cuts(names), figure),
        *mix_blocks(folder / "loss_combined" / "data"),
    ]


def main() -> None:
    """Print the numbers, or write them to `--out`."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--folder",
        type=Path,
        default=HERE,
        help="the study's folder (default: this one)",
    )
    ap.add_argument("--out", type=Path, help="write here (default: print)")
    a = ap.parse_args()
    text = "\n".join(lines(a.folder)) + "\n"
    if a.out is None:
        print(text, end="")
    else:
        a.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
