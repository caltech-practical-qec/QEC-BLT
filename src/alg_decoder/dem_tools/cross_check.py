"""
Check sampled loss slots of a DEM map against stim (a test, not a build step).

Each slot is spliced into the circuit alone and compiled by stim; the errors
stim reports must be those the map's ladder fires for a loss there. Errors
with p != 1/2 must match as sets, the p = 1/2 block by GF(2) span. The check
covers the map's assembly (ladder, mechanisms, edge table), not the splicer,
which both sides share.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

import alg_decoder.dem_tools.circuit_to_map.loss_dems as L
from alg_decoder.dem_tools.circuit_to_map.circuit import read
from alg_decoder.dem_tools.context import GAUGE_P

if TYPE_CHECKING:
    import stim

    from alg_decoder.dem_tools.circuit_to_map.dem_map import DemMap
    from alg_decoder.dem_tools.context import DemContext

logger = logging.getLogger(__name__)


def _rank(vs: list[int]) -> int:
    """
    Return the GF(2) rank of the bit vectors `vs`, each an int bit mask.
    """
    piv: dict[int, int] = {}
    for v in vs:
        while v and v.bit_length() - 1 in piv:
            v ^= piv[v.bit_length() - 1]
        if v:
            piv[v.bit_length() - 1] = v
    return len(piv)


def predicted(m: DemMap, li: int) -> list[int]:
    """
    List the loss mechanisms the map's ladder fires for a loss at a location.

    Args:
        m: The DEM map.
        li: The location.

    Returns:
        The loss-block indices of its member's mechanisms, every common
        mechanism on a later t node of its wire, every anti-common on its own
        round's t node or an earlier one, and the wire's all-round mechanisms;
        empty if the location is on no wire.

    """
    w = int(np.searchsorted(m.ladder.wire_meas, m.locations.loc_meas[li]))
    if (
        w == len(m.ladder.wire_meas)
        or m.ladder.wire_meas[w] != m.locations.loc_meas[li]
    ):
        return []
    rounds = range(m.ladder.round_ptr[w], m.ladder.round_ptr[w + 1])
    r = next(r for r in rounds if m.ladder.round_lo[r] <= li < m.ladder.round_hi[r])
    out = [
        int(c) for c in m.ladder.all_mech[m.ladder.all_meas == m.locations.loc_meas[li]]
    ]
    out += [
        int(c)
        for c, cr in zip(m.ladder.common_mech, m.ladder.common_round)
        if r < cr < rounds.stop
    ]
    # an anti-common fires iff the wire was not lost before its t node: lost
    # in its round or a later one
    out += [
        int(c)
        for c, ar in zip(m.ladder.anti_mech, m.ladder.anti_round)
        if rounds.start <= ar <= r
    ]
    for k in range(m.ladder.member_ptr[r], m.ladder.member_ptr[r + 1]):
        if (
            li
            in m.ladder.member_locs[
                m.ladder.member_loc_ptr[k] : m.ladder.member_loc_ptr[k + 1]
            ]
        ):
            out += [
                int(c)
                for c in m.ladder.member_mechs[
                    m.ladder.member_mech_ptr[k] : m.ladder.member_mech_ptr[k + 1]
                ]
            ]
    return out


def cross_check_stim(
    m: DemMap,
    ctx: DemContext,
    circuit: stim.Circuit,
    n_samples: int = 8,
    seed: int = 0,
    slots: Iterable[int] | None = None,
) -> int:
    """
    Count the loss slots whose stim DEM differs from the map's prediction.

    Logs a warning for each mismatch.

    Args:
        m: The DEM map of `circuit`.
        ctx: Its context, which supplies the mechanisms' H and L columns.
        circuit: The circuit.
        n_samples: Number of loss slots sampled when `slots` is None.
        seed: Seed of that sample.
        slots: The loss slots to check, indices of `I_ERROR` targets; a slot
            with no location is skipped. None samples `n_samples` of them.

    Returns:
        Number of mismatches.

    """
    flat = read(circuit)
    L._init_worker(flat)
    n_P, n_det = ctx.num_mech_pauli, ctx.num_detectors
    Hc, Lc = ctx.H_csr.tocsc(), ctx.L_csr.tocsc()
    erased = set(m.erased.tolist())

    def vec(sig: Sequence[Any]) -> int:
        return L._mask(list(sig[0]) + [n_det + o for o in sig[1]])

    def mech_vec(c: int) -> int:
        c = n_P + c
        return vec([x.indices[x.indptr[c] : x.indptr[c + 1]] for x in (Hc, Lc)])

    if slots is None:
        on = np.flatnonzero(m.locations.target_loc >= 0)
        rng = np.random.default_rng(seed)
        slots = sorted(rng.choice(on, size=min(n_samples, len(on)), replace=False))
    bad = 0
    for k in (k for k in slots if m.locations.target_loc[k] >= 0):
        li, q, layer = (
            int(m.locations.target_loc[k]),
            int(m.locations.target_qubit[k]),
            int(m.locations.target_layer[k]),
        )
        meas = int(m.locations.loc_meas[li])
        rows = L._compile_wire((meas, q, [layer], meas not in erased))[1][0]
        lm = m.loss_mechanisms
        a, b = lm.loc_mech_start[li], lm.loc_mech_end[li]
        p_at = dict(zip(lm.mech_of_edge[a:b].tolist(), lm.edge_probs[a:b].tolist()))
        fire = predicted(m, li)
        gauge = {c: abs(p_at.get(c, -1.0) - GAUGE_P) < 1e-9 for c in fire}
        pred_g = [mech_vec(c) for c in fire if gauge[c]]
        pred_h = {mech_vec(c) for c in fire if not gauge[c]}
        stim_g = [vec(s) for s, p in rows if abs(p - GAUGE_P) < 1e-9]
        stim_h = {vec(s) for s, p in rows if abs(p - GAUGE_P) >= 1e-9}
        span = _rank(pred_g) == _rank(stim_g) == _rank(pred_g + stim_g) == len(pred_g)
        if not (sorted(fire) == sorted(p_at) and span and pred_h == stim_h):
            bad += 1
            logger.warning("q%d layer %d (location %d): MISMATCH", q, layer, li)
    return bad
