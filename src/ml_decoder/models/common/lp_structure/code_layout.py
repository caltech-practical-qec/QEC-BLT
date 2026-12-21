"""
Plain-numpy view of a lifted-product code in physical qubit order.

`LPCodeView` collects the check matrices, logicals, Cayley table, base matrices and
per-position roles of a code with the memory layout of its experiment, every
group-indexed array in the order of `hx` and `hz`. `LPArrays` is the lifted-product
structure, which a context does not carry; `load_lp_arrays` reads it from the code's
`.npz`.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import numpy.typing as npt
from qec_atom.codes import CSSCode
from qec_atom.codes.css_code import load_code_arrays

from .memory_layout import MemoryBasis, MemoryLayout

__all__ = ["LPArrays", "LPCodeView", "load_lp_arrays", "physical_cayley_table"]

_LIFTED_PRODUCT = "LiftedProductCode"


@dataclasses.dataclass(frozen=True)
class LPArrays:
    """
    Lifted-product structure of a code, read straight from its `.npz` without GAP.

    Attributes:
        multiplication_table: uint32 `[group_order, group_order]` with
            `table[g, h] = index(g h)`.
        base_a: bool `[m_a, n_a, group_order]`, one indicator vector per entry.
        base_b: bool `[m_b, n_b, group_order]`, one indicator vector per entry,
            stored under the right-regular representation.
        qubit_relabeling: int64 `[group_order]` mapping GAP element index to
            physical index, or None when the code keeps GAP's element ordering.

    """

    multiplication_table: npt.NDArray[np.uint32]
    base_a: npt.NDArray[np.bool_]
    base_b: npt.NDArray[np.bool_]
    qubit_relabeling: npt.NDArray[np.int64] | None

    @property
    def group_order(self) -> int:
        """Return the order of the group."""
        return int(self.multiplication_table.shape[0])


def load_lp_arrays(path: str | Path, code: CSSCode) -> LPArrays:
    """
    Read the `LPArrays` of a code file and check that the file holds `code`.

    Args:
        path: The code's `.npz`, as QEC-Atom saves a `LiftedProductCode`.
        code: The code of the context the decoder is built on.

    Raises:
        ValueError: If the file holds no lifted-product code, or its check matrices
            differ from `code`'s.

    """
    data = load_code_arrays(Path(path))
    code_class = bytes(data["code_class"]).decode()
    if code_class != _LIFTED_PRODUCT:
        raise ValueError(
            f"{path} holds a {code_class}; an LP model needs the group structure of "
            f"a {_LIFTED_PRODUCT} file"
        )
    for name in ("hx", "hz"):
        if not np.array_equal(data[name].astype(bool), getattr(code, name)):
            raise ValueError(
                f"the {name} of {path} differs from the context's code "
                f"{code.name!r}; the LP arrays must come from the decoded code"
            )
    relabeling = (
        data["lp_qubit_relabelling"].astype(np.int64)
        if bool(data["lp_has_relabelling"])
        else None
    )
    return LPArrays(
        multiplication_table=data["lp_multiplication_table"].astype(np.uint32),
        base_a=data["lp_h_a"].astype(bool),
        base_b=data["lp_h_b"].astype(bool),
        qubit_relabeling=relabeling,
    )


def physical_cayley_table(lp: LPArrays) -> npt.NDArray[np.uint32]:
    """
    Return the Cayley table conjugated into physical qubit order.

    Both the table indices and its entries (element indices) are relabeled by the
    code's `qubit_relabeling`; without a relabeling the table is returned unchanged.

    Returns:
        uint32 `[group_order, group_order]`, entry `[p, q]` the physical index of the
        product of elements `p` and `q`.

    """
    table = np.asarray(lp.multiplication_table, dtype=np.int64)
    relabeling = lp.qubit_relabeling
    if relabeling is None:
        return table.astype(np.uint32)
    inverse = np.empty_like(relabeling)
    inverse[relabeling] = np.arange(relabeling.size, dtype=np.int64)
    return relabeling[table[np.ix_(inverse, inverse)]].astype(np.uint32)


def _sector_layout(
    count: int, group_order: int, role: str
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]]:
    """
    Split one sector of code positions into (group element, orbit) indices.

    Each sector is whole copies of the group, so position `i` is group element
    `i % group_order` of orbit `i // group_order`.

    Raises:
        ValueError: If `count` is not a multiple of `group_order`.

    """
    if count % group_order:
        raise ValueError(
            f"the {role} sector holds {count} qubits, which is not a multiple "
            f"of the group order {group_order}; the code is not a lifted product in "
            "block order"
        )
    within = np.arange(count, dtype=np.int32)
    return within % group_order, within // group_order


@dataclasses.dataclass(frozen=True)
class LPCodeView:
    """
    A lifted-product code with every array in physical order.

    `qubit_role`, `qubit_group_idx` and `qubit_orbit_idx` are indexed by code position
    (data qubits, then X checks, then Z checks), not by circuit qubit; `layout` maps
    code positions to circuit qubits.

    Attributes:
        cayley_table: uint32 `[group_order, group_order]`, `[g, h]` is the index of
            `g * h`, in physical order.
        qubit_role: int32 `[n + mx + mz]`, 0 data, 1 X ancilla, 2 Z ancilla.
        qubit_group_idx: int32 `[n + mx + mz]`, group element of each position.
        qubit_orbit_idx: int32 `[n + mx + mz]`, orbit of each position within its
            sector.
        base_a: Base matrix of the first LP factor, last axis in physical order.
        base_b: Base matrix of the second LP factor, last axis in physical order.
        logical_basis: `lp.logical_basis` code metadata, empty when absent.

    """

    hx: npt.NDArray[np.bool_]
    hz: npt.NDArray[np.bool_]
    lx: npt.NDArray[np.bool_]
    lz: npt.NDArray[np.bool_]
    cayley_table: npt.NDArray[np.uint32]
    qubit_role: npt.NDArray[np.int32]
    qubit_group_idx: npt.NDArray[np.int32]
    qubit_orbit_idx: npt.NDArray[np.int32]
    base_a: npt.NDArray[np.bool_]
    base_b: npt.NDArray[np.bool_]
    memory_basis: MemoryBasis
    layout: MemoryLayout
    group_order: int
    logical_basis: str

    @property
    def logical(self) -> npt.NDArray[np.bool_]:
        """Return the memory-basis logical matrix, row `i` being observable `i`."""
        return self.lz if self.memory_basis == "Z" else self.lx

    @property
    def num_observables(self) -> int:
        """Return the number of observables, one per logical row."""
        return int(self.logical.shape[0])

    @classmethod
    def from_code(cls, code: CSSCode, lp: LPArrays, layout: MemoryLayout) -> LPCodeView:
        """
        Build the view of a code under one memory layout.

        Args:
            code: The context's code.
            lp: The code's lifted-product structure (`load_lp_arrays`).
            layout: The memory layout of the context (`MemoryLayout.from_context`).

        Raises:
            ValueError: If `hx` or `hz` does not match `(mx, n)` or `(mz, n)`, or a
                sector is not whole copies of the group.

        """
        if code.hx.shape != (code.mx, code.n) or code.hz.shape != (code.mz, code.n):
            raise ValueError(
                f"code {code.name!r} has hx {code.hx.shape} and hz "
                f"{code.hz.shape}, which do not match (mx, n) = "
                f"({code.mx}, {code.n}) and (mz, n) = ({code.mz}, {code.n})"
            )
        group_order = lp.group_order
        relabeling = lp.qubit_relabeling
        if relabeling is None:
            base_a, base_b = np.asarray(lp.base_a), np.asarray(lp.base_b)
        else:
            inverse = np.empty_like(relabeling)
            inverse[relabeling] = np.arange(relabeling.size, dtype=np.int64)
            base_a, base_b = lp.base_a[..., inverse], lp.base_b[..., inverse]

        group_idx: list[npt.NDArray[np.int32]] = []
        orbit_idx: list[npt.NDArray[np.int32]] = []
        qubit_role: list[npt.NDArray[np.int32]] = []
        for role_code, (count, role) in enumerate(
            ((code.n, "data"), (code.mx, "X-check"), (code.mz, "Z-check"))
        ):
            group, orbit = _sector_layout(count, group_order, role)
            group_idx.append(group)
            orbit_idx.append(orbit)
            qubit_role.append(np.full(count, role_code, dtype=np.int32))

        return cls(
            hx=np.asarray(code.hx),
            hz=np.asarray(code.hz),
            lx=np.asarray(code.lx),
            lz=np.asarray(code.lz),
            cayley_table=physical_cayley_table(lp),
            qubit_role=np.concatenate(qubit_role),
            qubit_group_idx=np.concatenate(group_idx),
            qubit_orbit_idx=np.concatenate(orbit_idx),
            base_a=base_a,
            base_b=base_b,
            memory_basis=layout.memory_basis,
            layout=layout,
            group_order=group_order,
            logical_basis=str(code.metadata.get("lp", {}).get("logical_basis", "")),
        )
