"""
One shot's correlation patches for the C kernel: `patch.h`'s `PatchGraph`.

A `PatchGraph` holds the patches' static tables (each CSR by the graph's wire)
and the per-shot message state kept across ladder sweeps (`msg`, `ext`,
`have_ext`), which the kernel resets at every cold start.
"""

from __future__ import annotations

import ctypes
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import numpy.typing as npt

from .checkserial_bp import FLOAT_PTR, INT_PTR, UINT8_PTR

if TYPE_CHECKING:
    from ctypes import _Pointer

    class PatchPlan(Protocol):
        """
        What `shot_patch_graph` reads of a shot's pairs: the interface of
        `loss.correlation.Correlation`, which this package may not import.
        """

        @property
        def num_pairs(self) -> int:
            """Number of pairs, `n_pair`."""

        @property
        def logF(self) -> npt.NDArray[np.float32]:
            """float32 `[n_pair, 3, 3]` each pair's log factor."""

        @property
        def atom_ptr(self) -> npt.NDArray[np.int32]:
            """int32 `[n_wire + 1]` each wire's atoms, CSR."""

        @property
        def atom_share(self) -> npt.NDArray[np.float32]:
            """float32 `[n_atom]` each atom's share of its wire's loss."""

        @property
        def atom_member(self) -> npt.NDArray[np.int32]:
            """int32 `[n_atom]` its member in its round, or -1."""

        @property
        def atom_q(self) -> npt.NDArray[np.float32]:
            """float32 `[n_atom]` P(that member fires | lost there)."""

        def kernel_csr(self) -> dict[str, npt.NDArray[np.int32]]:
            """The kernels' endpoint CSR by wire (`patch.h` PatchGraph)."""


class PatchGraph(ctypes.Structure):
    """Mirrors `PatchGraph` in `patch.h`; the field order must match."""

    _fields_ = [
        ("n_patch", ctypes.c_int),
        ("logF", FLOAT_PTR),
        ("active", UINT8_PTR),
        ("lad_ep_ptr", INT_PTR),
        ("lad_ep_id", INT_PTR),
        ("lad_ep_rung", INT_PTR),
        ("anc_atom_ptr", INT_PTR),
        ("anc_atom_share", FLOAT_PTR),
        ("anc_atom_member", INT_PTR),
        ("anc_ep_ptr", INT_PTR),
        ("anc_ep_id", INT_PTR),
        ("anc_ep_atom", INT_PTR),
        ("msg", FLOAT_PTR),
        ("ext", FLOAT_PTR),
        ("have_ext", INT_PTR),
        ("st", ctypes.c_int),  # stride of active / msg / ext: 1 = one shot's
        ("anc_atom_q", FLOAT_PTR),
    ]


def _c(a: npt.ArrayLike, dtype: npt.DTypeLike) -> npt.NDArray[Any]:
    """C-contiguous, never empty (a zero-size array has no address to pass)."""
    a = np.ascontiguousarray(np.asarray(a).reshape(-1), dtype=dtype)
    return a if a.size else np.zeros(1, dtype=dtype)


def shot_patch_graph(
    plan: PatchPlan | None, active: npt.ArrayLike | None = None
) -> tuple[PatchGraph, dict[str, npt.NDArray[Any]]] | None:
    """
    Build one shot's `PatchGraph`.

    Args:
        plan: the shot's pairs (`loss.correlation.Correlation`, restricted to
            its view), or None.
        active: bool `[n_pair]`, True where the pair is active; None: every
            pair, as on a view that keeps only the wires the shot lost.

    Returns:
        `(PatchGraph, arrays)`, or None when the plan has no pair. Keep
        `arrays` alive while the struct is in use: the struct points into them.

    Raises:
        ValueError: If `active` is not one entry per pair.

    """
    if plan is None or plan.num_pairs == 0:
        return None
    csr = plan.kernel_csr()
    n = plan.num_pairs
    act = np.ones(n, dtype=bool) if active is None else np.asarray(active, dtype=bool)
    if act.shape != (n,):
        raise ValueError(f"active has shape {act.shape} for {n} pairs")
    a = {
        "logF": _c(plan.logF, np.float32),
        "active": _c(act, np.uint8),
        "lad_ep_ptr": _c(csr["lad_ep_ptr"], np.int32),
        "lad_ep_id": _c(csr["lad_ep_id"], np.int32),
        "lad_ep_rung": _c(csr["lad_ep_rung"], np.int32),
        "anc_atom_ptr": _c(plan.atom_ptr, np.int32),
        "anc_atom_share": _c(plan.atom_share, np.float32),
        "anc_atom_member": _c(plan.atom_member, np.int32),
        "anc_atom_q": _c(plan.atom_q, np.float32),
        "anc_ep_ptr": _c(csr["anc_ep_ptr"], np.int32),
        "anc_ep_id": _c(csr["anc_ep_id"], np.int32),
        "anc_ep_atom": _c(csr["anc_ep_atom"], np.int32),
        "msg": np.zeros(2 * n * 3, dtype=np.float32),
        "ext": np.zeros(2 * n * 3, dtype=np.float32),
        "have_ext": np.zeros(1, dtype=np.int32),
    }
    ptype: dict[np.dtype[Any], type[_Pointer[Any]]] = {
        np.dtype(np.float32): FLOAT_PTR,
        np.dtype(np.int32): INT_PTR,
        np.dtype(np.uint8): UINT8_PTR,
    }
    pg = PatchGraph(
        n_patch=n, st=1, **{k: v.ctypes.data_as(ptype[v.dtype]) for k, v in a.items()}
    )
    return pg, a


__all__ = ["PatchGraph", "shot_patch_graph"]
