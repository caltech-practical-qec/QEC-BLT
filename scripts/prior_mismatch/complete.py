"""
The exact model with every class: the classes ours lacks put on columns of their own.

On an X-memory shot the exact model can hold a *new* class that no column of
ours carries (a missing Pauli mechanism), and the exact arm E leaves it out.
This module gives the decoder a column for each such class, so that arm `Eall`
of `oracle_arms` decodes the shot's exact model in full. `columns` gives a
point's extension (every signature its blocks' scans found, sorted), `extend`
adds it to the `DemContext` as further Pauli mechanisms, off, and `turn_on`
turns on a shot's own new classes.

A new class is a class modulo the shot's gauge; its column carries one
representative signature, and the shot's live gauge mechanisms give the rest.
"""

from __future__ import annotations

import dataclasses
import hashlib
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

from scripts.prior_mismatch import gauge
from scripts.prior_mismatch.oracle import LIVE_MAX, llr_of

if TYPE_CHECKING:
    from scripts.prior_mismatch.census import Point, Shot

Array = npt.NDArray[Any]


def new_classes(point: Point, shot: Shot) -> list[tuple[int, float]]:
    """
    Give one shot's new classes.

    Args:
        point: the circuit.
        shot: the shot's two models.

    Returns:
        `(signature, probability)` per new class, by signature: the signature
        is the likeliest of the exact model's mechanisms in the class (ties:
        the smallest), the probability the class's (all its mechanisms
        combined, `gauge.merge`).

    Raises:
        AssertionError: If a new class has no mechanism of the exact model.

    """
    new = point.shift(shot).new
    if not new:
        return []
    best: dict[int, tuple[float, int]] = {}
    for sig, p in shot.exact:
        if p == gauge.GAUGE_P:
            continue  # as `gauge.merge` does
        r = shot.span.reduce(sig)
        if r in new and (r not in best or (p, -sig) > (best[r][0], -best[r][1])):
            best[r] = (p, sig)
    if missing := set(new) - set(best):
        raise AssertionError(f"{len(missing)} new classes have no exact mechanism")
    return sorted((best[r][1], new[r]) for r in new)


def num_bytes(num_bits: int) -> int:
    """The bytes a signature of `num_bits` bits is packed into."""
    return (num_bits + 7) // 8


def pack(sigs: list[int], num_bits: int) -> npt.NDArray[np.uint8]:
    """Signatures as uint8 `[len, num_bytes]` rows, bit t of a row is bit t."""
    width = num_bytes(num_bits)
    out = np.zeros((len(sigs), width), dtype=np.uint8)
    for i, s in enumerate(sigs):
        if s >> num_bits:
            raise ValueError(f"a signature has bits past {num_bits}")
        out[i] = np.frombuffer(s.to_bytes(width, "little"), dtype=np.uint8)
    return out


def unpack(rows: npt.NDArray[np.uint8], num_bits: int) -> npt.NDArray[np.uint8]:
    """Packed signatures as 0/1 uint8 `[len, num_bits]`."""
    bits: npt.NDArray[np.uint8] = np.unpackbits(
        rows, axis=1, count=num_bits, bitorder="little"
    )
    return bits


def columns(found: list[npt.NDArray[np.uint8]]) -> npt.NDArray[np.uint8]:
    """
    Give a point's extension: every packed signature of its blocks, once.

    Args:
        found: per block its packed signatures (`new_sig`).

    Returns:
        uint8 `[k, num_bytes]`, the distinct rows in lexicographic order.

    """
    rows = [r for r in found if len(r)]
    if not rows:
        return np.zeros((0, found[0].shape[1] if found else 0), dtype=np.uint8)
    unique: npt.NDArray[np.uint8] = np.unique(np.concatenate(rows), axis=0)
    return unique


def digest(ext: npt.NDArray[np.uint8]) -> str:
    """The sha256 of an extension (its shape and bytes): what a record names."""
    return hashlib.sha256(str(ext.shape).encode() + ext.tobytes()).hexdigest()


def extend(ctx: Any, ext: npt.NDArray[np.uint8]) -> Any:
    """
    Give the context with the extension's signatures as further Pauli mechanisms.

    They come after our Pauli mechanisms and before the loss mechanisms, so
    the loss model is unchanged. They are off at the largest live LLR
    (`LIVE_MAX`), since a one-check-type stage takes no frozen Pauli prior.
    The twin pairs are derived again on the new graph.

    Args:
        ctx: the point's `DemContext`.
        ext: the extension (`columns`), signatures over the detectors then the
            observables.

    Returns:
        A new `DemContext`; `ctx` is not changed.

    """
    from alg_decoder.dem_tools.context import derive_twin_pairs

    n_det, n_obs = int(ctx.num_detectors), int(ctx.num_observables)
    bits = unpack(ext, n_det + n_obs)
    n_p, k = int(ctx.num_mech_pauli), len(bits)

    def wider(m: sp.csr_matrix, new: Array) -> sp.csr_matrix:
        cols = [m[:, :n_p], sp.csr_matrix(new.T.astype(np.uint8)), m[:, n_p:]]
        out: sp.csr_matrix = sp.hstack(cols, format="csr", dtype=np.uint8)
        return out

    off = 1.0 / (1.0 + np.exp(LIVE_MAX))
    wide = dataclasses.replace(
        ctx,
        num_mech_pauli=n_p + k,
        num_mech=int(ctx.num_mech) + k,
        H_csr=wider(ctx.H_csr, bits[:, :n_det]),
        L_csr=wider(ctx.L_csr, bits[:, n_det:]),
        pauli_p=np.concatenate([np.asarray(ctx.pauli_p), np.full(k, off)]),
        pauli_llr=np.concatenate(
            [np.asarray(ctx.pauli_llr, np.float32), np.full(k, LIVE_MAX, np.float32)]
        ),
        twin_pairs=None,
        circuit_sha256=None,  # not the circuit's model any more
    )
    wide.twin_pairs = derive_twin_pairs(wide)
    return wide


def turn_on(
    llr: npt.NDArray[np.float32], first: int, new: list[list[tuple[int, float]]]
) -> npt.NDArray[np.float32]:
    """
    Turn on each shot's own new classes in priors on the extended context.

    Sets a shot's new classes at their exact probability; two classes of one
    shot on one column combine as independent events.

    Args:
        llr: float32 `[n_shots, n_mech]` priors on the extended context,
            changed in place.
        first: the extension's first column (the point's own Pauli count).
        new: per shot, `(column, probability)` of its new classes, the column
            an index into the extension.

    Returns:
        `llr`.

    """
    for i, classes in enumerate(new):
        on: dict[int, float] = {}
        for col, p in classes:
            on[col] = gauge.xor_p(on.get(col, 0.0), p)
        for col, p in on.items():
            llr[i, first + col] = min(float(llr_of(p)), LIVE_MAX)
    return llr
