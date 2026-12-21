"""
Assemble the `DemContext` from the map and the stage's numbers.

The graph holds the Pauli mechanisms with a non-zero prior (as in stim's own
DEM), then the loss mechanisms.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

from alg_decoder.dem_tools.context import DemContext
from alg_decoder.dem_tools.map_to_context.priors import llr

if TYPE_CHECKING:
    from alg_decoder.dem_tools.circuit_to_map.dem_map import DemMap
    from alg_decoder.dem_tools.circuit_to_map.ladder import Ladder
    from alg_decoder.dem_tools.map_to_context.members import Members
    from alg_decoder.dem_tools.map_to_context.pairs import Pairs
    from alg_decoder.dem_tools.map_to_context.priors import LocationPriors
    from alg_decoder.dem_tools.map_to_context.rounds import Rounds

#: The map's arrays a context carries as they are, by the map's part.
FROM_LOCATIONS = ("loc_meas",)
FROM_LOSS_MECHANISMS = (
    "mech_meas",
    "loc_mech_start",
    "loc_mech_end",
    "mech_of_edge",
    "edge_probs",
)
FROM_LADDER = (
    "loc_slot wire_meas round_ptr round_lo round_hi common_round common_mech "
    "member_ptr member_loc_ptr member_locs member_mech_ptr member_mechs "
    "all_mech all_meas"
).split()


def graph(
    H_P: sp.spmatrix, L_P: sp.spmatrix, H_loss: sp.spmatrix, L_loss: sp.spmatrix
) -> tuple[sp.csr_matrix, ...]:
    """
    Join the Pauli and the loss mechanisms into one graph.

    Args:
        H_P: `[n_det, n_mech_pauli]`: the Pauli mechanisms' detectors.
        L_P: `[n_obs, n_mech_pauli]`: their observables.
        H_loss: `[n_det, n_mech_loss]`: the loss mechanisms' detectors.
        L_loss: `[n_obs, n_mech_loss]`: their observables.

    Returns:
        `(H, L)`: the Pauli mechanisms then the loss mechanisms, CSR, uint8,
        int32 indices.

    """
    out = []
    for pauli_part, loss_part in ((H_P, H_loss), (L_P, L_loss)):
        M = sp.hstack([pauli_part, loss_part], format="csc").astype(np.uint8).tocsr()
        M.indptr, M.indices = M.indptr.astype(np.int32), M.indices.astype(np.int32)
        out.append(M)
    return tuple(out)


def assemble(
    m: DemMap,
    model: str,
    ladder: Ladder,
    p_P: npt.NDArray[np.float64],
    cond_llr: npt.NDArray[np.float32],
    mech_kind: npt.NDArray[np.integer[Any]],
    loc: LocationPriors,
    rnd: Rounds,
    mem: Members,
    corr: Pairs,
) -> DemContext:
    """
    Assemble the `DemContext` of the map `m` from the stage's numbers.

    Args:
        m: The DEM map.
        model: The loss model, "ladder" or "linear".
        ladder: The ladder the stage ran on (the map's own, or the linear
            model's empty one).
        p_P: float64 `[n_mech_pauli]`: the Pauli priors per mechanism of the
            map; a mechanism at 0 is left out of the graph.
        cond_llr: float32 `[n_mech_loss]`: the loss mechanisms' static LLRs.
        mech_kind: `[n_mech_loss]`: their kinds.
        loc: The location priors.
        rnd: The rounds' priors.
        mem: The members' probabilities.
        corr: The correlated pairs' factors.

    Returns:
        The context under the loss `model`.

    """
    keep = p_P > 0
    llr_P = llr(p_P[keep])
    H, L = graph(
        m.pauli.H_P[:, keep],
        m.pauli.L_P[:, keep],
        m.loss_mechanisms.H_loss,
        m.loss_mechanisms.L_loss,
    )
    n_P = int(keep.sum())
    return DemContext(
        num_mech_pauli=n_P,
        num_mech=n_P + m.loss_mechanisms.H_loss.shape[1],
        num_measurements=int(m.locations.num_measurements),
        # the unheralded slots that can change a measurement, not all of them
        num_unheralded_loss=int(m.locations.num_unheralded_affecting),
        num_detectors=H.shape[0],
        num_observables=L.shape[0],
        H_csr=H,
        L_csr=L,
        pauli_p=np.asarray(p_P[keep], np.float64),
        pauli_llr=llr_P,
        cond_llr=cond_llr,
        mech_kind=np.asarray(mech_kind, np.int8),
        **{k: getattr(m.locations, k) for k in FROM_LOCATIONS},
        **{k: getattr(m.loss_mechanisms, k) for k in FROM_LOSS_MECHANISMS},
        **{k: getattr(ladder, k) for k in FROM_LADDER},
        loc_prior=loc.prior,
        loc_hazard=loc.hazard,
        loc_share=loc.share,
        # `rnd.round_mass` is an intermediate of `members`, not carried
        wire_pre_prior=rnd.wire_pre_prior,
        round_prior=rnd.round_prior,
        round_P=rnd.round_P,
        cell_ptr=rnd.cell_ptr,
        cell_prior=rnd.cell_prior,
        member_p=mem.member_p,
        member_mech_p=mem.member_mech_p,
        round_p_empty=mem.round_p_empty,
        common_p=mem.common_p,
        all_p=mem.all_p,
        anti_round=np.asarray(ladder.anti_round, np.int32),
        anti_mech=np.asarray(ladder.anti_mech, np.int32),
        anti_p=mem.anti_p,
        anti_commons=bool(m.meta.get("anti_commons", False)),
        **corr._asdict(),
        model=model,
    )
