"""
Small atom-loss Z-memory circuits of CSS codes for the fast `dem_tools` tests.

Per round the X checks are measured, then the Z checks. As in QEC-Atom,
`I_ERROR(p)` follows resets, single-qubit gates, every two-qubit gate (then
`II_ERROR(p3)` on the pair when `p3 > 0`) and every idle layer, so commuting
has slots separated by single-qubit gates to merge.
"""

from __future__ import annotations

from typing import cast

import stim

STEANE = [[0, 0, 0, 1, 1, 1, 1], [0, 1, 1, 0, 0, 1, 1], [1, 0, 1, 0, 1, 0, 1]]


def _layers(pairs: list[tuple[int, int]]) -> list[list[tuple[int, int]]]:
    """
    Greedy parallel layers of two-qubit gates, no qubit twice in a layer.
    """
    out: list[list[tuple[int, int]]] = []
    for a, b in pairs:
        for layer in out:
            if not {a, b} & {q for pr in layer for q in pr}:
                layer.append((a, b))
                break
        else:
            out.append([(a, b)])
    return out


def steane_memory(
    rounds: int = 2, p: float = 1e-3, p3: float = 0.0, dep: float = 1e-3
) -> stim.Circuit:
    """
    Build a Z memory of the [[7,1,3]] Steane code (`css_memory`).

    Args:
        rounds: Number of rounds.
        p: The `I_ERROR` loss probability of every loss channel.
        p3: The `II_ERROR` pair-loss probability after each two-qubit gate; 0
            for none.
        dep: The depolarizing strength of the two-qubit gates, and of the
            readout flips; an idle qubit gets `dep / 10`.

    Returns:
        The circuit: data `[0, 7)`, X ancillas `[7, 10)`, Z ancillas `[10, 13)`.

    """
    return css_memory(STEANE, rounds, p, p3, dep)


def css_memory(
    Hx: list[list[int]],
    rounds: int = 2,
    p: float = 1e-3,
    p3: float = 0.0,
    dep: float = 1e-3,
    Hz: list[list[int]] | None = None,
) -> stim.Circuit:
    """
    Build a Z memory of the CSS code with X checks `Hx` and Z checks `Hz`.

    Args:
        Hx: The X checks, rows of 0/1 over the data qubits.
        rounds: Number of rounds; at least 1.
        p: The `I_ERROR` loss probability of every loss channel.
        p3: The `II_ERROR` pair-loss probability after each two-qubit gate; 0
            for none.
        dep: The depolarizing strength of the two-qubit gates, and of the
            readout flips; an idle qubit gets `dep / 10`.
        Hz: The Z checks; None for `Hx`. Rows must overlap `Hx`'s evenly.

    Returns:
        The circuit: data `[0, n)`, then the X ancillas, then the Z ancillas.

    """
    Hz = Hx if Hz is None else Hz
    mx, mz, n = len(Hx), len(Hz), len(Hx[0])
    DATA, XA = list(range(n)), list(range(n, n + mx))
    ZA = list(range(n + mx, n + mx + mz))
    c = stim.Circuit()
    allq = DATA + XA + ZA

    def loss(qs: list[int]) -> None:
        c.append("I_ERROR", qs, p)

    def gate_layer(pairs: list[tuple[int, int]]) -> None:
        c.append("CX", [q for pr in pairs for q in pr])
        c.append("DEPOLARIZE2", [q for pr in pairs for q in pr], dep)
        loss([q for pr in pairs for q in pr])
        if p3 > 0:
            c.append("II_ERROR", [q for pr in pairs for q in pr], p3)
        busy = {q for pr in pairs for q in pr}
        idle = [q for q in allq if q not in busy]
        c.append("DEPOLARIZE1", idle, dep / 10)
        loss(idle)
        c.append("TICK")

    c.append("R", allq)
    loss(allq)
    c.append("TICK")
    n_meas = 0
    prev_x: list[int] | None = None
    prev_z: list[int] | None = None
    for r in range(rounds):
        # X checks: H, CX anc -> data, H, measure
        c.append("H", XA)
        loss(XA)
        c.append("H", XA)  # H H = I: a second single-qubit gate, a second slot
        loss(XA)
        c.append("H", XA)
        loss(XA)
        for pairs in _layers(
            [(XA[i], k) for i in range(mx) for k in range(n) if Hx[i][k]]
        ):
            gate_layer(pairs)
        c.append("H", XA)
        loss(XA)
        c.append("X_ERROR", XA, dep)
        c.append("MR", XA)
        xm = list(range(n_meas, n_meas + mx))
        n_meas += mx
        if prev_x is not None:
            for a, b in zip(prev_x, xm):
                c.append(
                    "DETECTOR",
                    [stim.target_rec(a - n_meas), stim.target_rec(b - n_meas)],
                )
        prev_x = xm
        loss(XA)
        # Z checks: CX data -> anc, measure
        for pairs in _layers(
            [(k, ZA[i]) for i in range(mz) for k in range(n) if Hz[i][k]]
        ):
            gate_layer(pairs)
        c.append("X_ERROR", ZA, dep)
        c.append("MR", ZA)
        zm = list(range(n_meas, n_meas + mz))
        n_meas += mz
        for i, b in enumerate(zm):
            t = [stim.target_rec(b - n_meas)]
            if prev_z is not None:
                t.append(stim.target_rec(prev_z[i] - n_meas))
            c.append("DETECTOR", t)
        prev_z = zm
        loss(ZA)
        c.append("TICK")
    c.append("X_ERROR", DATA, dep)
    c.append("M", DATA)
    dm = list(range(n_meas, n_meas + n))
    n_meas += n
    for i in range(mz):
        t = [stim.target_rec(dm[k] - n_meas) for k in range(n) if Hz[i][k]]
        t.append(stim.target_rec(cast(list[int], prev_z)[i] - n_meas))  # rounds >= 1
        c.append("DETECTOR", t)
    c.append("OBSERVABLE_INCLUDE", [stim.target_rec(d - n_meas) for d in dm], 0)
    return c
