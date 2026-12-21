"""
Qubit and round layout of a memory circuit, from a `FullShotContext` or `WindowContext`.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Literal

import numpy as np
import numpy.typing as npt
from qec_atom.experiment import CircuitType, MemoryCircuitParams, QubitRole

if TYPE_CHECKING:
    from qec_atom.experiment import FullShotContext
    from qec_atom.experiment.window_context import WindowContext

__all__ = [
    "DATA",
    "X_ANCILLA",
    "Z_ANCILLA",
    "MemoryBasis",
    "CheckType",
    "MemoryLayout",
]

MemoryBasis = Literal["X", "Z"]

CheckType = Literal["X", "Z"]

DATA, X_ANCILLA, Z_ANCILLA = 0, 1, 2

_ROLE_CODES = {"data": DATA, "x_ancilla": X_ANCILLA, "z_ancilla": Z_ANCILLA}

#: Code instances of each circuit type: the live code, then the spare codes its
#: teleportation gadget receives the state in.
_CODE_INSTANCES: dict[CircuitType, int] = {"standard": 1, "onebit": 2, "knill": 3}


@dataclasses.dataclass(frozen=True)
class MemoryLayout:
    """
    Qubit and round layout of a standard or teleportation memory circuit.

    The circuit allocates `num_code_instances` codes of `n` data qubits each, then
    `mx` X ancillas and `mz` Z ancillas shared by every code. A standard memory has
    one code; a teleportation memory has the live code, index 0, and the spare codes
    of its teleportation gadget: one for `"onebit"`, two for `"knill"`. Rounds are
    1-based and round r is a teleportation round when `r % tele_period == 0`. `roles`
    holds the `QubitRole` of every qubit, as the context reports it.

    Raises:
        ValueError: On construction, if the layout is one the circuit builder would
            not emit.

    """

    n: int
    mx: int
    mz: int
    num_code_instances: int
    num_rounds: int
    circuit_type: CircuitType
    tele_period: int | None
    memory_basis: MemoryBasis
    roles: tuple[QubitRole, ...]

    def __post_init__(self) -> None:
        MemoryCircuitParams(
            self.memory_basis, self.num_rounds, self.circuit_type, self.tele_period
        )
        expected = _CODE_INSTANCES[self.circuit_type]
        if self.num_code_instances != expected:
            raise ValueError(
                f"circuit_type={self.circuit_type!r} lays out {expected} code "
                f"instances, not num_code_instances={self.num_code_instances}"
            )
        if len(self.roles) != self.num_qubits:
            raise ValueError(
                f"the layout allocates {self.num_qubits} qubits but holds "
                f"{len(self.roles)} qubit roles"
            )

    @classmethod
    def from_context(cls, context: FullShotContext | WindowContext) -> MemoryLayout:
        """
        Build the layout from a context's code, circuit parameters and qubit roles.

        Raises:
            ValueError: If a qubit has the role kind "other", or the layout is
                inconsistent.

        """
        others = [
            q for q, role in enumerate(context.qubit_roles) if role.kind == "other"
        ]
        if others:
            raise ValueError(
                f"qubits {others} have the role kind 'other'; the memory layout "
                "covers builder circuits, whose qubits are data or ancillas"
            )
        code, params = context.code, context.params
        return cls(
            n=code.n,
            mx=code.mx,
            mz=code.mz,
            num_code_instances=_CODE_INSTANCES[params.circuit_type],
            num_rounds=params.num_rounds,
            circuit_type=params.circuit_type,
            tele_period=params.tele_period,
            memory_basis=params.memory_basis,
            roles=context.qubit_roles,
        )

    @property
    def num_qubits(self) -> int:
        """Return the number of qubits the circuit allocates."""
        return self.num_code_instances * self.n + self.mx + self.mz

    @property
    def tele_rounds(self) -> tuple[int, ...]:
        """Return the teleportation rounds in increasing order; empty if standard."""
        if self.tele_period is None:
            return ()
        return tuple(
            r for r in range(1, self.num_rounds + 1) if r % self.tele_period == 0
        )

    @property
    def num_tele_rounds(self) -> int:
        """Return the number of teleportation rounds."""
        return len(self.tele_rounds)

    @property
    def num_readouts(self) -> int:
        """
        Return the number of data readouts.

        That is the final readout plus, per teleportation round, one readout of every
        code instance but the spare that receives the state.
        """
        return (self.num_code_instances - 1) * self.num_tele_rounds + 1

    @property
    def qubit_roles(self) -> npt.NDArray[np.int32]:
        """
        Return the role code of every qubit, int32 `[num_qubits]`.

        Codes are `DATA`, `X_ANCILLA` and `Z_ANCILLA`.
        """
        return np.array([_ROLE_CODES[role.kind] for role in self.roles], dtype=np.int32)

    def qubit_role(self, qubit: int) -> QubitRole:
        """
        Return the `QubitRole` of one qubit.

        Raises:
            ValueError: If `qubit` is outside `[0, num_qubits)`.

        """
        if not 0 <= qubit < self.num_qubits:
            raise ValueError(
                f"qubit {qubit} is outside the circuit, which allocates "
                f"{self.num_qubits}"
            )
        return self.roles[qubit]
