"""
Rotation-slot plans for GroupRoPE.

A plan partitions the attention `head_dim` into rotation slots, one per (irrep, kind),
and groups them by slot dimension at contiguous head offsets. This module builds the
default fwd/inv plan from the group irreps and holds the realness predicate shared by
planning and rotation-table building.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

logger = logging.getLogger(__name__)

REAL_ATOL = 1e-5

SlotKind = Literal["fwd", "inv"]


def is_real(mat: npt.NDArray[Any], atol: float = REAL_ATOL) -> bool:
    """Return True when every imaginary part of `mat` is at most `atol` in magnitude."""
    return bool(np.max(np.abs(mat.imag)) <= atol)


@dataclass(frozen=True)
class SlotEntry:
    """One rotation slot: an irrep index and the kind of kernel it carries."""

    irrep_idx: int
    kind: SlotKind


@dataclass
class SlotGroup:
    """
    Rotation slots of equal dimension at contiguous head offsets.

    Attributes:
        slot_dim: Head dimensions each slot spans.
        slots: The slots of this dimension, in allocation order.
        head_start: Offset in `head_dim` of the first slot of the group.

    """

    slot_dim: int
    slots: list[SlotEntry]
    head_start: int


@dataclass
class SlotPlan:
    """The slot groups of one attention head, ordered by ascending slot dimension."""

    groups: list[SlotGroup]


@dataclass(frozen=True)
class _IrrepEntry:
    """
    An irrep that survives conjugate-partner removal, with its slot dimensions.

    Attributes:
        orig_idx: Position of the irrep in the input dictionary.
        fwd_dim: Dimensions of its fwd slot.
        inv_dim: Dimensions of its inv slot, 0 when inv would repeat fwd.

    """

    orig_idx: int
    fwd_dim: int
    inv_dim: int


def _conjugate_dropped(mats: list[npt.NDArray[Any]]) -> set[int]:
    """
    Return the indices of the second member of each conjugate irrep pair.

    Partners are matched by character (conjugate characters if and only if conjugate
    irreps), because their matrices come in unrelated bases. Irreps with a real
    character are never dropped.
    """
    chars = [np.trace(m, axis1=1, axis2=2) for m in mats]
    dropped: set[int] = set()
    for i in range(len(mats)):
        if i in dropped:
            continue
        if is_real(chars[i]):
            continue
        for j in range(i + 1, len(mats)):
            if j in dropped or mats[j].shape != mats[i].shape:
                continue
            if np.allclose(chars[j], chars[i].conj(), atol=REAL_ATOL):
                dropped.add(j)
                break
    return dropped


def _build_irrep_entries(
    irrep_matrices: dict[str, npt.NDArray[Any]],
) -> list[_IrrepEntry]:
    """
    Return the irreps without conjugate partners, each with its fwd and inv dimensions.

    A 1-dimensional irrep takes a 2-dimensional fwd slot and no inv slot. A real irrep
    of dimension `d` takes `d` for each, a complex one `2 * d` for each.
    """
    mats = list(irrep_matrices.values())
    dropped = _conjugate_dropped(mats)
    entries: list[_IrrepEntry] = []

    for i, mat in enumerate(mats):
        if i in dropped:
            continue

        d = mat.shape[1]

        if d == 1:
            entries.append(_IrrepEntry(orig_idx=i, fwd_dim=2, inv_dim=0))
        elif is_real(mat):
            entries.append(_IrrepEntry(orig_idx=i, fwd_dim=d, inv_dim=d))
        else:
            entries.append(_IrrepEntry(orig_idx=i, fwd_dim=2 * d, inv_dim=2 * d))

    return entries


def _group_slot_triples(
    slot_triples: list[tuple[int, SlotKind, int]],
    head_pos: int = 0,
) -> list[SlotGroup]:
    """
    Bucket (irrep index, kind, slot dimension) triples into groups of equal dimension.

    Groups are ordered by ascending slot dimension and laid out at contiguous offsets
    starting at `head_pos`.
    """
    buckets: dict[int, list[tuple[int, SlotKind]]] = defaultdict(list)
    for irrep_idx, kind, slot_dim in slot_triples:
        buckets[slot_dim].append((irrep_idx, kind))

    groups: list[SlotGroup] = []
    for slot_dim in sorted(buckets.keys()):
        bucket = buckets[slot_dim]
        group_slots = [
            SlotEntry(irrep_idx=irrep_idx, kind=kind) for irrep_idx, kind in bucket
        ]
        groups.append(
            SlotGroup(slot_dim=slot_dim, slots=group_slots, head_start=head_pos)
        )
        head_pos += len(bucket) * slot_dim

    return groups


def _quotient_slot_triples(
    irrep_matrices: dict[str, npt.NDArray[Any]],
    budget: int,
) -> list[tuple[int, SlotKind, int]]:
    """
    Allocate fwd and inv slots over the irreps until `budget` dimensions are used.

    Irreps are visited in dictionary order, repeatedly, skipping an irrep whose fwd and
    inv pair no longer fits, until `budget` is full or nothing fits. A warning is
    logged when dimensions stay unrotated.

    Args:
        irrep_matrices: Irrep matrices keyed by name, `[group_order, dim, dim]` each.
        budget: Head dimensions available.

    Returns:
        (irrep index, kind, slot dimension) triples in allocation order.

    """
    irrep_entries = _build_irrep_entries(irrep_matrices)

    slot_triples: list[tuple[int, SlotKind, int]] = []
    accum = 0

    while accum < budget:
        made_progress = False
        for entry in irrep_entries:
            needed = entry.fwd_dim + entry.inv_dim
            if accum + needed > budget:
                continue
            slot_triples.append((entry.orig_idx, "fwd", entry.fwd_dim))
            accum += entry.fwd_dim
            if entry.inv_dim > 0:
                slot_triples.append((entry.orig_idx, "inv", entry.inv_dim))
                accum += entry.inv_dim
            made_progress = True
            if accum == budget:
                break
        if not made_progress:
            break

    if accum < budget:
        logger.warning(
            "head_dim %d covered at %.1f%% (%d dims left unrotated)",
            budget,
            100.0 * accum / budget if budget else 100.0,
            budget - accum,
        )

    return slot_triples


def build_quotient_slot_plan(
    irrep_matrices: dict[str, npt.NDArray[Any]],
    head_dim: int,
) -> SlotPlan:
    """
    Build the default fwd/inv slot plan for a head of `head_dim` dimensions.

    Args:
        irrep_matrices: Irrep matrices keyed by name, `[group_order, dim, dim]` each.
        head_dim: Dimensions of one attention head.

    """
    slot_triples = _quotient_slot_triples(irrep_matrices, head_dim)
    return SlotPlan(groups=_group_slot_triples(slot_triples))


__all__ = [
    "SlotEntry",
    "SlotGroup",
    "SlotKind",
    "SlotPlan",
    "build_quotient_slot_plan",
    "is_real",
]
