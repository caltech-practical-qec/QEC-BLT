"""
A circuit's DEM cut into one DEM per unit, each holding the mechanisms it owns.

QEC-Atom cuts a memory circuit's Pauli DEM into blocks
(`qec_atom.unit_structure.UnitBlock`); this module cuts the decoder's DEM
(`DemContext`: Pauli mechanisms and loss model) the same way, so the two can be
compared block by block. Only tests call it. Ownership is QEC-Atom's: a Pauli
mechanism belongs to the unit of its earliest detector, a loss location to the
unit of its first slot (`location_units`).

    dems = unit_dems(ctx, layout.unit_detectors, layout.unit_meas,
                     location_units(circuit, dem_map.locations, layout.unit_detectors))
    differing_body_units(dems)   # [] when every body unit is the same DEM
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

if TYPE_CHECKING:
    import os

    import stim

    from alg_decoder.dem_tools.context import DemContext

#: Decimal digits a probability is rounded to when units are compared
#: (QEC-Atom's `PROBABILITY_DIGITS`).
DIGITS = 12


@dataclass(frozen=True)
class UnitDem:
    """
    One unit's DEM: the Pauli mechanisms and the loss locations it owns.

    Attributes:
        unit: 0 the prologue, `[1, k + 1)` the body units, k + 1 the epilogue.
        detectors: its detector rows in the circuit, `[lo, hi)`.
        meas: its measurements in the circuit, `[lo, hi)`.
        pauli_mechs: int64 `[n_pauli]`, the DEM indices of its Pauli mechanisms.
        pauli_h: `pauli_h[i]`: their detectors in unit `unit + i` (QEC-Atom's
            `h_diag`, then `h_sub[i - 1]`), uint8 CSR, local rows.
        pauli_l: their observables, uint8 CSR `[n_obs, n_pauli]`.
        pauli_p: float64 `[n_pauli]`, their probabilities.
        locs: int64 `[n_loc]`, the DEM indices of its loss locations.
        loc_meas: int64 `[n_loc]`, each one's heralding measurement, from `meas[0]`.
        loc_prior: float64 `[n_loc]`, P(its wire's first loss is here).
        loc_hazard: float64 `[n_loc]`, its hazard (`DemContext`).
        loc_edge_ptr: int64 `[n_loc + 1]`, CSR into `edge_mech` and `edge_p`.
        edge_mech: int64 `[n_edge]`, the mechanism an edge enables, into `loss_mechs`.
        edge_p: float64 `[n_edge]`, P(that mechanism | loss).
        loss_mechs: int64 `[n_loss]`, `DemContext` loss indices its locations enable.
        loss_h: `loss_h[i]`: their detectors in unit `unit + i`, uint8 CSR, local rows.
        loss_l: their observables, uint8 CSR `[n_obs, n_loss]`.
        loss_kind: int8 `[n_loss]`, their `context.KIND_*`.

    """

    unit: int
    detectors: tuple[int, int]
    meas: tuple[int, int]
    pauli_mechs: npt.NDArray[np.int64]
    pauli_h: tuple[sp.csr_matrix, ...]
    pauli_l: sp.csr_matrix
    pauli_p: npt.NDArray[np.float64]
    locs: npt.NDArray[np.int64]
    loc_meas: npt.NDArray[np.int64]
    loc_prior: npt.NDArray[np.float64]
    loc_hazard: npt.NDArray[np.float64]
    loc_edge_ptr: npt.NDArray[np.int64]
    edge_mech: npt.NDArray[np.int64]
    edge_p: npt.NDArray[np.float64]
    loss_mechs: npt.NDArray[np.int64]
    loss_h: tuple[sp.csr_matrix, ...]
    loss_l: sp.csr_matrix
    loss_kind: npt.NDArray[np.int8]


class _LocationLayers(Protocol):
    """What `location_units` reads of a DEM map's `locations`."""

    @property
    def loc_layer(self) -> npt.ArrayLike:
        """Each location's first slot's layer (`I_ERROR` ordinal)."""
        ...


def location_units(
    circuit: str | os.PathLike[str] | stim.Circuit,
    locations: _LocationLayers,
    unit_detectors: npt.ArrayLike,
) -> npt.NDArray[np.int64]:
    """
    The unit of each loss location: the unit of the first detector at or after
    its first slot; a slot after the last detector is the last unit's.

    Args:
        circuit: the circuit the DEM map was built from, or its file.
        locations: the DEM map's `locations`.
        unit_detectors: the units' first detectors, then the detector count.

    Returns:
        int64 `[n_loc]`, each location's unit.

    Raises:
        ValueError: If a location's layer is past the circuit's `I_ERROR`s.

    """
    from alg_decoder.dem_tools.circuit_to_map.circuit import read

    cut = np.asarray(unit_detectors, np.int64)
    seen = 0
    before_list: list[int] = []
    for ins in read(circuit):
        if ins.name == "DETECTOR":
            seen += 1
        elif ins.name == "I_ERROR":
            before_list.append(seen)
    before = np.asarray(before_list, np.int64)
    layer = np.asarray(locations.loc_layer, np.int64)
    if layer.size and layer.max() >= before.size:
        raise ValueError("a location's layer is past the circuit's I_ERRORs")
    return _unit_of(before[layer], cut)


def _unit_of(
    rows: npt.NDArray[np.int64], cut: npt.NDArray[np.int64]
) -> npt.NDArray[np.int64]:
    """
    The unit of each detector row (`cut`: the units' first rows, then the
    end); a row at the end belongs to the last unit.
    """
    return np.minimum(np.searchsorted(cut, rows, side="right") - 1, cut.size - 2)


def _extent(
    Hc: sp.csc_matrix,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Each column's first and last row (-1, -1 for an empty column)."""
    first = np.full(Hc.shape[1], -1, np.int64)
    last = np.full(Hc.shape[1], -1, np.int64)
    n = np.diff(Hc.indptr)
    full = np.flatnonzero(n)
    if full.size:
        starts = Hc.indptr[full]
        first[full] = np.minimum.reduceat(Hc.indices, starts)[: full.size]
        last[full] = np.maximum.reduceat(Hc.indices, starts)[: full.size]
    return first, last


def _row_blocks(
    H: sp.csr_matrix, cut: npt.NDArray[np.int64], unit: int, reach: int
) -> tuple[sp.csr_matrix, ...]:
    """`H`'s rows of units `[unit, unit + reach]`, one CSR block each."""
    return tuple(
        H[int(cut[unit + i]) : int(cut[unit + i + 1])].astype(np.uint8).tocsr()
        for i in range(reach + 1)
    )


def unit_dems(
    ctx: DemContext,
    unit_detectors: npt.ArrayLike,
    unit_meas: npt.ArrayLike,
    loc_unit: npt.ArrayLike,
) -> list[UnitDem]:
    """
    A DEM cut into one `UnitDem` per unit.

    Args:
        ctx: the DEM.
        unit_detectors: the units' first detectors, then the detector count.
        unit_meas: the units' first measurements, then the measurement count.
        loc_unit: each loss location's unit (`location_units`).

    Returns:
        One `UnitDem` per unit, in order.

    Raises:
        ValueError: On units that do not cover the DEM's detectors and
            measurements, a Pauli mechanism that flips no detector (no unit
            owns it), and a loss mechanism that flips a detector of a unit
            before its location's.

    """
    cut = np.asarray(unit_detectors, np.int64)
    meas = np.asarray(unit_meas, np.int64)
    if cut[0] != 0 or cut[-1] != ctx.num_detectors or meas[-1] != ctx.num_measurements:
        raise ValueError(
            f"units cover detectors [0, {cut[-1]}) and measurements [0, {meas[-1]}); "
            f"the DEM has {ctx.num_detectors} and {ctx.num_measurements}"
        )
    if cut.size != meas.size:
        raise ValueError("unit_detectors and unit_meas count different units")
    n_units = cut.size - 1
    H = ctx.H_csr.tocsc()
    L = ctx.L_csr.tocsc()
    nP = int(ctx.num_mech_pauli)

    first, last = _extent(H[:, :nP])
    if (first < 0).any():
        raise ValueError(f"{int((first < 0).sum())} Pauli mechanisms flip no detector")
    owner = _unit_of(first, cut)
    p_reach = _unit_of(last, cut) - owner

    lfirst, llast = _extent(H[:, nP:])
    loc_unit = np.asarray(loc_unit, np.int64)
    out: list[UnitDem] = []
    for u in range(n_units):
        cols = np.flatnonzero(owner == u)
        reach = int(p_reach[cols].max()) if cols.size else 0
        reach = min(reach, n_units - 1 - u)
        Hu = H[:, cols].tocsr()

        locs = np.flatnonzero(loc_unit == u)
        lo, hi = ctx.loc_mech_start[locs], ctx.loc_mech_end[locs]
        ptr = np.concatenate([[0], np.cumsum(hi - lo)]).astype(np.int64)
        edges = (
            np.concatenate([np.arange(a, b) for a, b in zip(lo, hi)]).astype(np.int64)
            if locs.size
            else np.zeros(0, np.int64)
        )
        enabled = np.asarray(ctx.mech_of_edge, np.int64)[edges]
        loss_mechs = np.unique(enabled)
        has = lfirst[loss_mechs] >= 0
        early = has & (_unit_of(np.maximum(lfirst[loss_mechs], 0), cut) < u)
        if early.any():
            raise ValueError(
                f"unit {u}: {int(early.sum())} loss mechanisms flip a detector of an "
                "earlier unit than their location's"
            )
        lreach = (
            int((_unit_of(llast[loss_mechs[has]], cut) - u).max()) if has.any() else 0
        )
        lreach = min(lreach, n_units - 1 - u)
        Hl = H[:, nP + loss_mechs].tocsr()

        out.append(
            UnitDem(
                unit=u,
                detectors=(int(cut[u]), int(cut[u + 1])),
                meas=(int(meas[u]), int(meas[u + 1])),
                pauli_mechs=cols,
                pauli_h=_row_blocks(Hu, cut, u, reach),
                pauli_l=L[:, cols].astype(np.uint8).tocsr(),
                pauli_p=np.asarray(ctx.pauli_p, np.float64)[cols],
                locs=locs,
                loc_meas=np.asarray(ctx.loc_meas, np.int64)[locs] - meas[u],
                loc_prior=np.asarray(ctx.loc_prior, np.float64)[locs],
                loc_hazard=np.asarray(ctx.loc_hazard, np.float64)[locs],
                loc_edge_ptr=ptr,
                edge_mech=np.searchsorted(loss_mechs, enabled).astype(np.int64),
                edge_p=np.asarray(ctx.edge_probs, np.float64)[edges],
                loss_mechs=loss_mechs,
                loss_h=_row_blocks(Hl, cut, u, lreach),
                loss_l=L[:, nP + loss_mechs].astype(np.uint8).tocsr(),
                loss_kind=np.asarray(ctx.mech_kind, np.int8)[loss_mechs],
            )
        )
    return out


def _mech_keys(
    h: tuple[sp.csr_matrix, ...], l: sp.csr_matrix
) -> list[tuple[tuple[int, ...], ...]]:
    """Per mechanism: the rows it flips in each block, and its observables."""
    blocks = [b.tocsc() for b in (*h, l)]
    return [
        tuple(
            tuple(sorted(b.indices[b.indptr[j] : b.indptr[j + 1]].tolist()))
            for b in blocks
        )
        for j in range(l.shape[1])
    ]


def unit_form(d: UnitDem) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    """
    The unit's DEM up to the order of its mechanisms and locations. Two units
    have the same DEM if and only if their forms are equal.

    Args:
        d: the unit's DEM.

    Returns:
        The multiset of its Pauli mechanisms (supports, probability) and of
        its loss locations (the measurement that flags their loss, prior,
        hazard, and the multiset of the mechanisms they enable, each with its
        probability and kind), as sorted tuples.

    """
    pauli = sorted(
        (k, round(float(p), DIGITS))
        for k, p in zip(_mech_keys(d.pauli_h, d.pauli_l), d.pauli_p)
    )
    cols = [
        (k, int(kind)) for k, kind in zip(_mech_keys(d.loss_h, d.loss_l), d.loss_kind)
    ]
    locs = sorted(
        (
            int(d.loc_meas[i]),
            round(float(d.loc_prior[i]), DIGITS),
            round(float(d.loc_hazard[i]), DIGITS),
            tuple(
                sorted(
                    (round(float(d.edge_p[e]), DIGITS), cols[d.edge_mech[e]])
                    for e in range(d.loc_edge_ptr[i], d.loc_edge_ptr[i + 1])
                )
            ),
        )
        for i in range(d.locs.size)
    )
    return tuple(pauli), tuple(locs)


def differing_body_units(dems: list[UnitDem]) -> list[int]:
    """
    The body units whose DEM differs from the first body unit's, by
    `unit_form`. Forms compare rows by index, so the last body unit, whose
    imprint lands in the epilogue, matches when the epilogue opens with a body
    unit's detectors in the same order (which QEC-Atom requires of a structure
    it parses).

    Args:
        dems: every unit's DEM, in order (`unit_dems`).

    Returns:
        The differing body units, from `[1, k + 1)`; empty when the body
        repeats.

    """
    body = dems[1:-1]
    if not body:
        return []
    ref = unit_form(body[0])
    return [d.unit for d in body[1:] if unit_form(d) != ref]


def pauli_dem_text(d: UnitDem) -> str:
    """
    The unit's Pauli mechanisms as stim `error` lines over its own
    detectors and then those of the units it reaches (QEC-Atom's block DEMs'
    layout: a block's detectors, then its imprint rows).

    Args:
        d: the unit's DEM.

    Returns:
        The lines, each ending in a newline.

    """
    offsets = np.concatenate([[0], np.cumsum([b.shape[0] for b in d.pauli_h])])
    blocks = [b.tocsc() for b in d.pauli_h]
    L = d.pauli_l.tocsc()
    lines: list[str] = []
    for j, p in enumerate(d.pauli_p):
        dets = [
            int(offsets[i]) + int(r)
            for i, b in enumerate(blocks)
            for r in sorted(b.indices[b.indptr[j] : b.indptr[j + 1]])
        ]
        obs = sorted(int(o) for o in L.indices[L.indptr[j] : L.indptr[j + 1]])
        targets = " ".join([f"D{x}" for x in dets] + [f"L{o}" for o in obs])
        lines.append(f"error({float(p):.17g}) {targets}")
    return "\n".join(lines) + "\n"


__all__ = [
    "UnitDem",
    "differing_body_units",
    "location_units",
    "pauli_dem_text",
    "unit_dems",
    "unit_form",
]
