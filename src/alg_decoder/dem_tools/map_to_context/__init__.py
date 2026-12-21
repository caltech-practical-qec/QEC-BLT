"""
Stage 2, per noise point (fast): a `DemMap` and its noise to the `DemContext`.

Steps, in order: `noise` -> `priors` -> `rounds` -> `members` -> `pairs` ->
`assemble`, each returning a NamedTuple. One map serves both loss models; the
"linear" model changes only the starting hazards and the structure
(`linear`). `lossless_context` runs the same steps on a bare `(H, L, priors)`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

from alg_decoder.dem_tools.context import (
    MODELS,
    DemContext,
    circuit_sha256,
    derive_twin_pairs,
    ladder_index,
)
from alg_decoder.dem_tools.map_to_context import (
    assemble,
    linear,
    members,
    noise,
    pairs,
    priors,
    rounds,
)

if TYPE_CHECKING:
    import os

    import stim

    from alg_decoder.dem_tools.circuit_to_map.dem_map import DemMap
    from alg_decoder.dem_tools.map_to_context.priors import LocationPriors


def _check_model(model: str) -> None:
    if model not in MODELS:
        raise ValueError(f"model {model!r}: one of {MODELS}")


def map_to_context(
    m: DemMap,
    circuit: stim.Circuit | str | os.PathLike[str] | None = None,
    *,
    p_pauli: npt.ArrayLike | None = None,
    p_I: npt.ArrayLike | None = None,
    p_II: npt.ArrayLike | None = None,
    model: str = "ladder",
) -> DemContext:
    """
    Build the `DemContext` of the `DemMap` `m` at one noise point.

    Args:
        m: The DEM map.
        circuit: A circuit (or .stim path) with the map's structure, checked
            by structure hash, whose noise to use; None to use the arrays.
        p_pauli: Per Pauli component, its disjoint probability; None: the map's.
        p_I: Per `I_ERROR` target; None: the map's.
        p_II: Per `II_ERROR` pair; None: the map's.
        model: "ladder" (default) or "linear".

    Returns:
        The context, stamped with `circuit`'s sha256 when `circuit` is given.

    Raises:
        ValueError: If `model` is not in `context.MODELS` or the noise is
            invalid.

    """
    _check_model(model)
    p = noise.noise(m, circuit, p_pauli, p_I, p_II)
    p_P = priors.pauli_priors(m.pauli, p.p_pauli)
    p_I_model = p.p_I
    if model == "linear":
        p_I_model = linear.independent_p_I(m.locations, m.corr_loc, p.p_I, p.p_II)
    loc = priors.location_priors(m.locations, p_I_model)
    ctx = context_from_priors(m, p_P, loc, p.p_II, model=model)
    if circuit is not None:
        import stim

        if not isinstance(circuit, stim.Circuit):
            circuit = stim.Circuit.from_file(str(circuit))
        ctx.circuit_sha256 = circuit_sha256(circuit)
    return ctx


def context_from_priors(
    m: DemMap,
    p_P: npt.NDArray[np.float64],
    loc: LocationPriors,
    p_II: npt.NDArray[np.float64],
    *,
    model: str = "ladder",
) -> DemContext:
    """
    Build the `DemContext` of the map `m` from its priors.

    The context takes the map's lost-readout model if it has loss mechanisms,
    and its twin pairs are derived here.

    Args:
        m: The DEM map.
        p_P: float64 `[n_mech_pauli]`: its Pauli mechanisms' priors.
        loc: Its location priors.
        p_II: float64 `[n_pair]`: its pairs' probabilities.
        model: "ladder" (default) or "linear".

    Returns:
        The context, without a circuit stamp.

    Raises:
        ValueError: If `model` is not in `context.MODELS` or a pair or prior
            is invalid.

    """
    _check_model(model)
    ladder, corr_loc, p_II = linear.structure(m, model, p_II)
    ix = ladder_index(ladder, len(m.locations.loc_meas))
    rnd = rounds.rounds(ladder, ix, loc.prior)
    mem = members.members(ladder, m.loss_mechanisms, ix, loc, rnd)
    corr = pairs.pairs(corr_loc, m.locations, ladder, ix, loc, p_II, rnd)
    cond = priors.cond_llr(m.loss_mechanisms, loc.share)
    kind = priors.loss_mech_kinds(m.loss_mechanisms)
    ctx = assemble.assemble(m, model, ladder, p_P, cond, kind, loc, rnd, mem, corr)
    ctx.twin_pairs = derive_twin_pairs(ctx)
    if ctx.num_mech_loss:
        ctx.lost_readout = m.meta["lost_readout"]
    return ctx


def lossless_context(
    H: npt.ArrayLike | sp.spmatrix,
    L: npt.ArrayLike | sp.spmatrix,
    priors_P: npt.ArrayLike,
) -> DemContext:
    """
    Build the context of a Pauli-only DEM given as matrices.

    Args:
        H: `[n_det, n_mech]`, GF(2), any sparse or dense form.
        L: `[n_obs, n_mech]`, GF(2), any sparse or dense form.
        priors_P: `[n_mech]`: the mechanisms' priors.

    Returns:
        The lossless context (no circuit stamp, no lost-readout model).

    Raises:
        ValueError: If `H` or `L` is not 0/1, the shapes disagree, or a prior
            is outside (0, 1).

    """
    H, L = sp.csr_matrix(H, dtype=np.uint8), sp.csr_matrix(L, dtype=np.uint8)
    for M in (H, L):
        M.sum_duplicates()
        M.eliminate_zeros()  # a stored zero would become a kernel edge
        if M.nnz and int(M.data.max()) > 1:
            raise ValueError("H and L must be GF(2) matrices with 0/1 entries")
    if L.shape[1] != H.shape[1]:
        raise ValueError(f"L has {L.shape[1]} columns, H has {H.shape[1]}")
    p = np.asarray(priors_P, np.float64).reshape(-1)
    if p.size != H.shape[1]:
        raise ValueError(f"{p.size} priors for {H.shape[1]} mechanisms")
    if not np.all((p > 0) & (p < 1)):
        raise ValueError("every prior must lie strictly inside (0, 1)")
    from alg_decoder.dem_tools.circuit_to_map.circuit import Noise
    from alg_decoder.dem_tools.circuit_to_map.dem_map import DemMap
    from alg_decoder.dem_tools.circuit_to_map.ladder import ladder
    from alg_decoder.dem_tools.circuit_to_map.locations import Locations
    from alg_decoder.dem_tools.circuit_to_map.loss_mechanisms import loss_mechanisms
    from alg_decoder.dem_tools.circuit_to_map.pauli import PauliMap

    locs = Locations.empty()
    loss_mechs = loss_mechanisms(locs, [], H.shape[0], L.shape[0])
    m = DemMap(
        meta={"structure_hash": "", "lost_readout": "zeroed", "commute": False},
        pauli=PauliMap.of_graph(sp.csc_matrix(H), sp.csc_matrix(L)),
        locations=locs,
        loss_mechanisms=loss_mechs,
        ladder=ladder(locs, loss_mechs),
        corr_loc=np.zeros((0, 2), np.int32),
        erased=np.zeros(0, np.int64),
        noise=Noise.empty(),
    )
    loc = priors.location_priors(locs, np.zeros(0))
    return context_from_priors(m, p, loc, np.zeros(0))


__all__ = ["context_from_priors", "lossless_context", "map_to_context"]
