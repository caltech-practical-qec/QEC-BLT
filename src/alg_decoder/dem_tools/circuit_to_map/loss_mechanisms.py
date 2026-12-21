"""
Merge the per-location loss DEMs into loss mechanisms and an edge table.

A signature is the set of detectors and observables an error flips. Rows with
one signature at one location combine by XOR. Within a wire, every location
with a given signature points to one mechanism, so an error at several
positions becomes one variable with a support. Mechanisms are never shared
across wires: each is enabled by exactly one measurement's loss flag
(`mech_meas`), which per-shot masking needs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

if TYPE_CHECKING:
    from alg_decoder.dem_tools.circuit_to_map.locations import Locations
    from alg_decoder.dem_tools.circuit_to_map.loss_dems import Row, Signature


class LossMechanisms(NamedTuple):
    """
    Loss mechanisms and the location -> mechanism edge table.

    A mechanism is one loss error of one wire; an edge is one (location,
    mechanism) pair, in CSR over locations.

    Attributes:
        H_loss: `[n_det, n_mech_loss]`: each mechanism's detectors.
        L_loss: `[n_obs, n_mech_loss]`: its observables.
        mech_meas: int64 `[n_mech_loss]`: its wire's heralding measurement.
        loc_mech_start: int32 `[n_loc]`: location k's edges start here.
        loc_mech_end: int32 `[n_loc]`: and end here.
        mech_of_edge: int32 `[n_edge]`: the mechanism a loss there enables.
        edge_probs: float64 `[n_edge]`: its probability p_{e,k}.

    """

    H_loss: sp.csc_matrix
    L_loss: sp.csc_matrix
    mech_meas: npt.NDArray[np.int64]
    loc_mech_start: npt.NDArray[np.int32]
    loc_mech_end: npt.NDArray[np.int32]
    mech_of_edge: npt.NDArray[np.int32]
    edge_probs: npt.NDArray[np.float64]


def _xor(p: float, q: float) -> float:
    """Return the probability that exactly one of two independent events occurs."""
    return p * (1.0 - q) + q * (1.0 - p)


def loss_mechanisms(
    locs: Locations, rows: list[list[Row]], n_det: int, n_obs: int
) -> LossMechanisms:
    """
    Build the loss mechanisms of `rows` and the location -> mechanism edges.

    Args:
        locs: The circuit's locations.
        rows: Per location, its loss DEM's rows `[((dets, obs), p)]`.
        n_det: Number of detectors.
        n_obs: Number of observables.

    Returns:
        The mechanisms and edge table.

    Raises:
        ValueError: If a wire's locations are not contiguous.

    """
    loc_meas = locs.loc_meas
    if np.any(np.diff(loc_meas) < 0):
        raise ValueError("a wire's locations are not contiguous (loc_meas decreases)")

    signatures: list[Signature]
    mech_meas: list[int]
    edge_mech: list[int]
    edge_p: list[float]
    signatures, mech_meas, edge_mech, edge_p = [], [], [], []
    loc_edges = np.zeros(len(loc_meas) + 1, np.int64)
    mech_of_signature: dict[Signature, int]
    wire: np.int64 | None
    mech_of_signature, wire = {}, None
    for k, m in enumerate(loc_meas):
        if m != wire:  # mechanisms are per wire
            mech_of_signature, wire = {}, m

        merged: dict[
            Signature, float
        ] = {}  # this location's errors: signature -> XOR of its rows' p
        for signature, p in rows[k]:
            if signature in merged:
                merged[signature] = _xor(merged[signature], p)
            else:
                merged[signature] = p

        for signature, p in merged.items():
            if signature not in mech_of_signature:
                mech_of_signature[signature] = len(signatures)
                signatures.append(signature)
                mech_meas.append(int(m))
            edge_mech.append(mech_of_signature[signature])
            edge_p.append(p)
        loc_edges[k + 1] = len(edge_mech)

    def block(part: int, n_rows: int) -> sp.csc_matrix:
        """
        Build the 0/1 detector (part 0) or observable (part 1) matrix, one
        column per mechanism.
        """
        ptr = np.cumsum([0] + [len(sig[part]) for sig in signatures])
        idx = np.asarray([i for sig in signatures for i in sig[part]], np.int32)
        data = np.ones(len(idx), np.uint8)
        return sp.csc_matrix((data, idx, ptr), shape=(n_rows, len(signatures)))

    return LossMechanisms(
        H_loss=block(0, n_det),
        L_loss=block(1, n_obs),
        mech_meas=np.asarray(mech_meas, np.int64),
        loc_mech_start=loc_edges[:-1].astype(np.int32),
        loc_mech_end=loc_edges[1:].astype(np.int32),
        mech_of_edge=np.asarray(edge_mech, np.int32),
        edge_probs=np.asarray(edge_p, np.float64),
    )
