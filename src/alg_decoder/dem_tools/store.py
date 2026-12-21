"""
Save a `DemContext` to one stamped npz and load it back.

The file holds every context field, the sha256 of the circuit it was built
from, and free-form JSON stamps (noise, lost-readout model, ...). Loading
refuses a file whose circuit or stamps differ from what the caller asks for.
A file without twin pairs loads with them derived.
"""

from __future__ import annotations

import json
import os
from dataclasses import fields
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

from alg_decoder.dem_tools.context import (
    OPTIONAL_FIELDS,
    DemContext,
    circuit_sha256,
    derive_twin_pairs,
)

if TYPE_CHECKING:
    import stim

#: The `DemContext` fields saved as the file's stamps, not as `ctx_` arrays:
#: `circuit_sha256` is the file's own stamp, `lost_readout` one of `stamps`.
_STAMP_FIELDS = ("circuit_sha256", "lost_readout")
#: A file path, as `np.load` and `np.savez_compressed` take it.
_Path = str | os.PathLike[str]
#: The extra arrays saved beside a context, by npz key.
_Tables = dict[str, npt.NDArray[Any]]

FORMAT = "dem_context/4"  # /4 holds `model`, which a /3 file lacks
#: The formats `load_dem_context` reads. A /3 file has no `model` and loads as
#: a ladder context, the field's default.
READABLE = (FORMAT, "dem_context/3")
#: The on-disk name of each `DemContext` field the format stores under another
#: name: a file keeps `ctx_<on-disk name>`. A field not listed is saved under
#: its own name.
ON_DISK = {
    "num_mech_pauli": "n_vars_lossless",
    "num_mech": "n_vars_aug",
    "num_measurements": "n_meas_all",
    "num_detectors": "n_checks",
    "num_observables": "n_obs",
    "mech_meas": "col_meas",
    "mech_kind": "col_kind",
    "num_unheralded_loss": "n_unheralded_loss",
    "loc_mech_start": "loc_col_start",
    "loc_mech_end": "loc_col_end",
    "mech_of_edge": "col_of_edge",
    "common_mech": "common_col",
    "member_mech_ptr": "member_col_ptr",
    "member_mechs": "member_cols",
    "member_mech_p": "member_col_p",
    "all_mech": "all_col",
}


def _key(name: str) -> str:
    """Return the npz key of `DemContext` field `name`."""
    return f"ctx_{ON_DISK.get(name, name)}"


def _unset(v: Any) -> bool:
    """Whether an optional field is at its default: False or an empty array."""
    return v is False or (not isinstance(v, bool) and np.size(v) == 0)


def save_context(
    path: _Path,
    ctx: DemContext,
    circuit: stim.Circuit | _Path,
    tables: _Tables | None = None,
    **stamps: Any,
) -> None:
    """
    Write `ctx` and `tables` to one npz, stamped with `circuit`'s sha256.

    Args:
        path: The npz file to write.
        ctx: The context; fields are saved under their on-disk names
            (`ON_DISK`), except `lost_readout`, which becomes a stamp.
        circuit: The circuit the context was built from (a `stim.Circuit` or
            a .stim path).
        tables: Extra arrays saved beside the context, by npz key.
        **stamps: Free-form stamps with JSON values.

    Raises:
        ValueError: If `ctx`'s circuit or lost-readout stamp disagrees with
            `circuit` or `stamps`.

    """
    sha = circuit_sha256(_unflat(circuit))
    if ctx.circuit_sha256 is not None and ctx.circuit_sha256 != sha:
        raise ValueError("the context was built from another circuit (sha256)")
    if ctx.lost_readout is not None:
        given = stamps.get("lost_readout", ctx.lost_readout)
        if given != ctx.lost_readout:
            raise ValueError(
                f"the context models a lost readout as {ctx.lost_readout!r}, "
                f"the lost_readout stamp says {given!r}"
            )
        stamps["lost_readout"] = ctx.lost_readout
    out = {
        "format": np.array(FORMAT),
        "circuit_sha256": np.array(sha),
        "stamps_json": np.array(json.dumps(stamps, sort_keys=True)),
        **(tables or {}),
    }
    for fld in fields(ctx):
        if fld.name in _STAMP_FIELDS:
            continue
        v = getattr(ctx, fld.name)
        if sp.issparse(v):
            for k in ("data", "indices", "indptr", "shape"):
                out[f"{_key(fld.name)}_{k}"] = np.asarray(getattr(v, k))
        elif v is not None and not (fld.name in OPTIONAL_FIELDS and _unset(v)):
            out[_key(fld.name)] = np.asarray(v)
    # numpy's stub also matches **out against `allow_pickle: bool`
    np.savez_compressed(path, **out)  # type: ignore[arg-type]


@overload
def load_dem_context(
    path: _Path,
    circuit: stim.Circuit | _Path | None = ...,
    return_tables: Literal[False] = ...,
    **stamps: Any,
) -> DemContext: ...
@overload
def load_dem_context(
    path: _Path,
    circuit: stim.Circuit | _Path | None,
    return_tables: Literal[True],
    **stamps: Any,
) -> tuple[DemContext, _Tables]: ...
@overload
def load_dem_context(
    path: _Path,
    circuit: stim.Circuit | _Path | None = ...,
    *,
    return_tables: Literal[True],
    **stamps: Any,
) -> tuple[DemContext, _Tables]: ...
@overload
def load_dem_context(
    path: _Path,
    circuit: stim.Circuit | _Path | None = ...,
    return_tables: bool = ...,
    **stamps: Any,
) -> DemContext | tuple[DemContext, _Tables]: ...
def load_dem_context(
    path: _Path,
    circuit: stim.Circuit | _Path | None = None,
    return_tables: bool = False,
    **stamps: Any,
) -> DemContext | tuple[DemContext, _Tables]:
    """
    Load the `DemContext` that `save_context` wrote.

    Args:
        path: The npz file `save_context` wrote (a `READABLE` format).
        circuit: The circuit the context must have been built from (a
            `stim.Circuit` or a .stim path), or None to skip that check.
        return_tables: Also return the extra arrays saved beside the context.
        **stamps: Stamps the file must carry, with these values.

    Returns:
        The context, with `circuit_sha256` and `lost_readout` from the file's
        stamps and `twin_pairs` derived if the file has none; with
        `return_tables`, the pair of it and the extra arrays by npz key.

    Raises:
        ValueError: If the format is not `READABLE`, or the circuit or a stamp
            differs from what is asked.

    """
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    if str(d.get("format")) not in READABLE:
        raise ValueError(f"{path} is not a {' or '.join(READABLE)} file")
    if circuit is not None and str(d["circuit_sha256"]) != circuit_sha256(
        _unflat(circuit)
    ):
        raise ValueError(f"{path} was built from another circuit (sha256)")
    have = json.loads(str(d["stamps_json"]))
    if bad := {k: (have.get(k), v) for k, v in stamps.items() if have.get(k) != v}:
        raise ValueError(f"{path} was built with other options (have, want): {bad}")
    kw: dict[str, Any] = {}
    for fld in fields(DemContext):
        if fld.name in _STAMP_FIELDS:
            continue
        key = _key(fld.name)
        if f"{key}_data" in d:
            parts = (d[f"{key}_data"], d[f"{key}_indices"], d[f"{key}_indptr"])
            kw[fld.name] = sp.csr_matrix(parts, shape=tuple(d[f"{key}_shape"]))
        elif key in d:
            kw[fld.name] = d[key].item() if d[key].ndim == 0 else d[key]
    kw["circuit_sha256"] = str(d["circuit_sha256"])
    kw["lost_readout"] = have.get("lost_readout")
    ctx = DemContext(**kw)
    if ctx.twin_pairs is None:
        ctx.twin_pairs = derive_twin_pairs(ctx)
    if not return_tables:
        return ctx
    stamp_keys = ("format", "circuit_sha256", "stamps_json")
    return ctx, {
        k: v for k, v in d.items() if not k.startswith("ctx_") and k not in stamp_keys
    }


def _unflat(circuit: stim.Circuit | _Path) -> stim.Circuit:
    """
    Return the circuit, reading it first if given as a .stim path.
    """
    import stim

    return (
        circuit
        if isinstance(circuit, stim.Circuit)
        else stim.Circuit.from_file(str(circuit))
    )


def stamps(path: _Path) -> dict[str, Any]:
    """
    Read the stamps `save_context` wrote into `path`, and its circuit sha256.

    Args:
        path: The npz file `save_context` wrote.

    Returns:
        The stamps by name, plus `"circuit_sha256"`.

    Raises:
        ValueError: If the file is not a `READABLE` format.

    """
    with np.load(path) as z:
        if str(z["format"]) not in READABLE:
            raise ValueError(f"{path} is not a {' or '.join(READABLE)} file")
        return {
            **json.loads(str(z["stamps_json"])),
            "circuit_sha256": str(z["circuit_sha256"]),
        }


__all__ = [
    "FORMAT",
    "ON_DISK",
    "READABLE",
    "load_dem_context",
    "save_context",
    "stamps",
]
