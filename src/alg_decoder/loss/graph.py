"""
The kernels' loss-aware factor graph, built from a `DemContext`.

`FactorGraph` holds the `DemContext`'s CSR arrays under their own names,

    wire -> rounds (round_ptr) -> members (member_ptr) -> mechanisms
            (member_mech_ptr, member_mechs)
         -> commons (common_ptr, common_mech)

with global mechanism indices (`num_mech_pauli + c`, the H column), int32
indices and float32 probabilities. Probabilities stay probabilities, not logs:
the C sweep takes `logf` itself, and a numpy log would differ in the last bit.
The linear model's graph has no wire.

A mechanism on several ladder nodes gets one appended column per further node,
identical in H and L, so the ladder stays a tree. Only one copy can fire, and
`FactorGraph.fold` XORs a correction back onto the original.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

from alg_decoder.dem_tools.context import DemContext
from alg_decoder.loss import diagnostics
from alg_decoder.loss.correlation import Correlation, correlate
from alg_decoder.loss.loss_model import LossModel
from alg_decoder.loss.masking import BIG_LLR
from alg_decoder.loss.soft_merge import twin_pairs_of

logger = logging.getLogger(__name__)

Int8Array = npt.NDArray[np.int8]
Int32Array = npt.NDArray[np.int32]
Int64Array = npt.NDArray[np.int64]
Float32Array = npt.NDArray[np.float32]


@dataclass(frozen=True)
class FactorGraph:
    """
    The ladder factor graph the kernels run, and the masking inputs, for one
    DEM (`factor_graph`).

    Columns are global: Pauli mechanisms, then loss mechanisms, then one
    appended column per degenerate copy. Wires are in the `DemContext`'s order,
    rounds in time order within a wire, members in their round's order.

    Attributes:
        num_mech_pauli: Number of Pauli mechanisms, `n_P`.
        num_mech: Number of the kernels' columns: Pauli, loss, and copies.
        num_measurements: The loss flags' axis; 0 for a DEM without loss.
        H_csr: uint8 `[n_det, num_mech]` check matrix; a copy repeats its original.
        L_csr: uint8 `[n_obs, num_mech]` the kernels' observable matrix, alike.
        copy_of: int64 `[n_copy]` each appended column's original, in column order.
        num_shared_mechs: Number of the DEM's mechanisms copied (on several nodes).
        mech_meas: int64 `[num_mech - n_P]` the measurement heralding each loss column.
        cond_llr: float32 `[num_mech - n_P]` static loss LLRs (masking's open value
            and blend target); a copy's is its original's.
        channel_llr_base: float32 `[num_mech]` Pauli LLRs, loss at `masking.BIG_LLR`.
        wire_meas: int64 `[n_wire]` each wire's heralding measurement.
        round_ptr: int32 `[n_wire + 1]` each wire's rounds.
        round_P: float32 `[n_round]` P(round | wire lost).
        round_p_empty: float32 `[n_round]` P(no member | round).
        common_ptr: int32 `[n_round + 1]` each round's commons (on its opening t node).
        common_mech: int32 `[n_common]` their columns.
        common_p: float32 `[n_common]` their firing probabilities.
        member_ptr: int32 `[n_round + 1]` each round's members.
        member_p: float32 `[n_member]` P(member | round).
        member_mech_ptr: int32 `[n_member + 1]` each member's mechanisms.
        member_mechs: int32 `[n_member_mech]` their columns.
        member_mech_p: float32 `[n_member_mech]` P(mechanism | member); 1 if single.
        all_mech: int32 `[n_all]` all-round mechanisms (no factor; opened at `all_llr`).
        all_meas: int64 `[n_all]` their wire's measurement.
        all_llr: float32 `[n_all]` their open LLR, `log((1 - all_p) / all_p)`.
        max_rounds: Most rounds of one wire (0 without wires).
        max_members: Most members of one round.
        max_dummy: Most mechanisms of one member.
        max_commons: Most commons of one round.
        corr: The correlated pairs (`loss.correlation`); None without patches.
        twin_pairs: int64 `[n_twin, 2]` (Pauli, loss) DEM mechanism pairs identical
            in the whole DEM's H and L, read by the soft merge.
        det_check_type: int8 `[n_det]` each detector's check type; None if absent.
        anti_round: int32 `[n_anti]` each anti-common's round (empty unless the DEM
            has anti-commons; no kernel runs them).
        anti_mech: int32 `[n_anti]` their columns.
        anti_p: float32 `[n_anti]` their firing probabilities.

    """

    num_mech_pauli: int
    num_mech: int
    num_measurements: int
    H_csr: sp.csr_matrix
    L_csr: sp.csr_matrix
    copy_of: Int64Array
    num_shared_mechs: int
    mech_meas: Int64Array
    cond_llr: Float32Array
    channel_llr_base: Float32Array

    wire_meas: Int64Array
    round_ptr: Int32Array
    round_P: Float32Array
    round_p_empty: Float32Array
    common_ptr: Int32Array
    common_mech: Int32Array
    common_p: Float32Array
    member_ptr: Int32Array
    member_p: Float32Array
    member_mech_ptr: Int32Array
    member_mechs: Int32Array
    member_mech_p: Float32Array

    all_mech: Int32Array
    all_meas: Int64Array
    all_llr: Float32Array

    max_rounds: int
    max_members: int
    max_dummy: int
    max_commons: int

    corr: Correlation | None
    twin_pairs: Int64Array
    det_check_type: Int8Array | None = None
    anti_round: Int32Array = field(default_factory=lambda: np.zeros(0, np.int32))
    anti_mech: Int32Array = field(default_factory=lambda: np.zeros(0, np.int32))
    anti_p: Float32Array = field(default_factory=lambda: np.zeros(0, np.float32))

    @property
    def num_anti(self) -> int:
        """Number of anti-common nodes."""
        return int(self.anti_mech.size)

    @property
    def num_wires(self) -> int:
        """Number of wires."""
        return int(self.wire_meas.size)

    @property
    def num_mech_dem(self) -> int:
        """Number of the DEM's own mechanisms: the columns before the copies."""
        return int(self.num_mech - self.copy_of.size)

    @property
    def chain_wires(self) -> Int64Array:
        """
        The wires of two or more rounds, in order: the ones the sweep runs as
        a t/r chain (the ladders).
        """
        return np.flatnonzero(np.diff(self.round_ptr) >= 2)

    @property
    def group_wires(self) -> Int64Array:
        """
        The one-round wires with members, in order: the ones the sweep runs as
        an unconditional exclusion (the groups).
        """
        r = self.round_ptr[:-1]
        one = np.diff(self.round_ptr) == 1
        has_members = np.zeros(self.num_wires, dtype=bool)
        has_members[one] = self.member_ptr[r[one] + 1] > self.member_ptr[r[one]]
        return np.flatnonzero(one & has_members)

    def fold(self, corrections: npt.ArrayLike) -> npt.NDArray[Any]:
        """
        Fold corrections in the kernels' columns back onto the DEM's
        mechanisms, each copy XORed into its original.

        Args:
            corrections: 0/1 `[..., num_mech]` corrections.

        Returns:
            `[..., num_mech_dem]` of the same dtype; the input itself when the
            graph has no copy.

        """
        c = np.asarray(corrections)
        if not self.copy_of.size:
            return c
        out = c[..., : self.num_mech_dem].copy()
        for k, orig in enumerate(self.copy_of.tolist()):
            out[..., orig] ^= c[..., self.num_mech_dem + k]
        return out

    def expand(self, channel_llr: npt.ArrayLike) -> npt.NDArray[np.float32]:
        """
        Extend per-mechanism priors from the DEM's mechanisms to the kernels'
        columns: each copy takes its original's prior.

        Args:
            channel_llr: `[..., num_mech_dem]` (or already `[..., num_mech]`)
                LLRs, a host or a cupy array.

        Returns:
            float32 `[..., num_mech]`, C-contiguous, on the device of
            `channel_llr`.

        Raises:
            ValueError: If the last axis is neither width.

        """
        if type(channel_llr).__module__.split(".")[0] == "cupy":
            return self._expand_on_device(channel_llr)  # type: ignore[no-any-return]
        llr = np.ascontiguousarray(channel_llr, dtype=np.float32)
        if llr.shape[-1] == self.num_mech:
            return llr
        if llr.shape[-1] != self.num_mech_dem:
            raise ValueError(
                f"priors over {llr.shape[-1]} mechanisms; the DEM has "
                f"{self.num_mech_dem}"
            )
        return np.ascontiguousarray(
            np.concatenate([llr, llr[..., self.copy_of]], axis=-1)
        )

    def _expand_on_device(self, channel_llr: Any) -> Any:
        """`expand` of a cupy array, on the card."""
        import cupy as cp

        llr = cp.ascontiguousarray(channel_llr, dtype=cp.float32)
        if llr.shape[-1] == self.num_mech:
            return llr
        if llr.shape[-1] != self.num_mech_dem:
            raise ValueError(
                f"priors over {llr.shape[-1]} mechanisms; the DEM has "
                f"{self.num_mech_dem}"
            )
        copies = llr[..., cp.asarray(self.copy_of, dtype=cp.int64)]
        return cp.ascontiguousarray(cp.concatenate([llr, copies], axis=-1))


def _maxima(
    round_ptr: Int32Array,
    member_ptr: Int32Array,
    member_mech_ptr: Int32Array,
    common_ptr: Int32Array,
) -> dict[str, int]:
    """The widths the CPU sweep sizes its scratch from."""

    def widest(ptr: Int32Array) -> int:
        return int(np.diff(ptr).max(initial=0))

    return {
        "max_rounds": widest(round_ptr),
        "max_members": widest(member_ptr),
        "max_dummy": widest(member_mech_ptr),
        "max_commons": widest(common_ptr),
    }


def _refuse(dem: DemContext) -> None:
    """
    Refuse what the graph cannot hold: a common or anti-common on a wire's
    first round, and a loss mechanism both all-round and on a ladder node
    (a DEM construction bug: the masking and the sweep would both set it).
    """
    on_node = np.concatenate(
        [
            np.asarray(dem.common_mech),
            np.asarray(dem.member_mechs),
            np.asarray(dem.anti_mech),
        ]
    ).astype(np.int64)
    both = np.intersect1d(np.asarray(dem.all_mech, dtype=np.int64), on_node)
    if both.size:
        raise ValueError(
            f"{both.size} loss mechanism(s) both all-round and on a ladder node "
            f"(a common or a member), e.g. loss mechanism {int(both[0])}: a "
            "mechanism is in one class only (a DEM construction bug)"
        )
    n_round = len(dem.round_lo)
    first_round = np.zeros(n_round, dtype=bool)
    first_round[np.asarray(dem.round_ptr[:-1])[np.diff(dem.round_ptr) > 0]] = True
    for kind, rounds in (("common", dem.common_round), ("anti-common", dem.anti_round)):
        on_first = first_round[np.asarray(rounds, dtype=np.int64)]
        if on_first.any():
            raise ValueError(
                f"{int(on_first.sum())} {kind} errors on a wire's first round: a "
                f"{kind} sits on the t node that opens a round after the first"
            )


def _copies(
    num_mech: int,
    common_mech: Int64Array,
    common_round: Int64Array,
    member_mechs: Int64Array,
    member_mech_round: Int64Array,
) -> tuple[Int64Array, Int64Array, Int64Array]:
    """
    Give every ladder node its own column: a mechanism's first node, in round
    order and commons before members, keeps its column; each later one gets
    the next appended column.

    Args:
        num_mech: The DEM's mechanisms; the copies' columns follow them.
        common_mech: int64 `[n_common]` the commons' global columns.
        common_round: int64 `[n_common]` their rounds.
        member_mechs: int64 `[n_member_mech]` the members' global columns.
        member_mech_round: int64 `[n_member_mech]` their rounds.

    Returns:
        `(common_col, member_col, copy_of)`: each common's and each member
        edge's column, and each appended column's original.

    """
    col = np.concatenate([common_mech, member_mechs])
    n_common = common_mech.size
    is_member = np.arange(col.size) >= n_common
    order = np.lexsort(
        (
            np.arange(col.size),
            is_member,
            np.concatenate([common_round, member_mech_round]),
        )
    )
    _, first = np.unique(col[order], return_index=True)
    later = np.ones(col.size, dtype=bool)
    later[first] = False
    copied = order[later]  # the nodes after a mechanism's first, in node order
    copy_of = col[copied]
    col = col.copy()
    col[copied] = num_mech + np.arange(copied.size)
    return col[:n_common], col[n_common:], copy_of


def factor_graph(dem: DemContext, loss_model: LossModel | None = None) -> FactorGraph:
    """
    Build the kernels' factor graph of a DEM under a loss model.

    A pure function of its arguments. Under `correlation_patches` the ladder is
    first split at the correlated pairs' cells (`loss.correlation.correlate`).
    Logs a warning for degenerate copies and for each diagnostic finding
    (`loss.diagnostics`).

    Args:
        dem: The DEM's general context, ladder or linear.
        loss_model: The decoder's loss model; None: the default.

    Returns:
        The factor graph.

    Raises:
        ValueError: If the DEM puts a node where the graph cannot hold it
            (`_refuse`), or the correlated pairs cannot be put on the graph
            (`loss.correlation.correlate`).

    """
    model = LossModel.of(loss_model)
    _refuse(dem)
    n_P = int(dem.num_mech_pauli)
    f32 = np.float32
    # the ladder the kernels run: the DEM's, or split at its pairs' cells
    corr: Correlation | None = None
    lad: Any = dem
    if model.correlation_patches:
        lad, corr = correlate(dem)
    n_round = len(lad.round_P)

    # the commons grouped by their round, in their own order within one
    common_round = np.asarray(lad.common_round, dtype=np.int64)
    by_round = np.argsort(common_round, kind="stable")
    common_ptr = np.zeros(n_round + 1, dtype=np.int32)
    np.cumsum(np.bincount(common_round, minlength=n_round), out=common_ptr[1:])

    round_ptr = np.asarray(lad.round_ptr, dtype=np.int32)
    member_ptr = np.asarray(lad.member_ptr, dtype=np.int32)
    member_mech_ptr = np.asarray(lad.member_mech_ptr, dtype=np.int32)
    member_round = np.repeat(np.arange(n_round), np.diff(member_ptr))
    common_col, member_col, copy_of = _copies(
        int(dem.num_mech),
        np.asarray(lad.common_mech, dtype=np.int64)[by_round] + n_P,
        common_round[by_round],
        np.asarray(lad.member_mechs, dtype=np.int64) + n_P,
        np.repeat(member_round, np.diff(member_mech_ptr)),
    )
    num_shared = int(np.unique(copy_of).size)
    if num_shared:
        logger.warning(
            "%d loss mechanisms sit on several ladder nodes (D8): the decoder "
            "gives each node its own copy, %d columns appended to H and L. A "
            "circuit-design signal, not an error.",
            num_shared,
            copy_of.size,
        )
    diagnostics.warn(diagnostics.diagnose(dem, lad, corr, girth=False))
    H, L = sp.csr_matrix(dem.H_csr), sp.csr_matrix(dem.L_csr)
    if copy_of.size:
        H = sp.hstack([H, H[:, copy_of]], format="csr")
        L = sp.hstack([L, L[:, copy_of]], format="csr")
    loss_of = np.concatenate(  # each loss column's DEM loss mechanism
        [np.arange(dem.num_mech_loss), copy_of - n_P]
    )
    all_p = np.asarray(dem.all_p, dtype=np.float64)
    return FactorGraph(
        num_mech_pauli=n_P,
        num_mech=int(dem.num_mech) + int(copy_of.size),
        # a DEM without loss mechanisms reads no loss flag
        num_measurements=int(dem.num_measurements) if dem.num_mech_loss else 0,
        H_csr=H,
        L_csr=L,
        copy_of=copy_of,
        num_shared_mechs=num_shared,
        mech_meas=np.asarray(dem.mech_meas, dtype=np.int64)[loss_of],
        cond_llr=np.asarray(dem.cond_llr, dtype=f32)[loss_of],
        channel_llr_base=np.concatenate(
            [
                np.asarray(dem.pauli_llr, dtype=f32),
                np.full(loss_of.size, BIG_LLR, dtype=f32),
            ]
        ),
        wire_meas=np.asarray(dem.wire_meas, dtype=np.int64),
        round_ptr=round_ptr,
        round_P=np.asarray(lad.round_P, dtype=f32),
        round_p_empty=np.asarray(lad.round_p_empty, dtype=f32),
        common_ptr=common_ptr,
        common_mech=common_col.astype(np.int32),
        common_p=np.asarray(lad.common_p, dtype=f32)[by_round],
        member_ptr=member_ptr,
        member_p=np.asarray(lad.member_p, dtype=f32),
        member_mech_ptr=member_mech_ptr,
        member_mechs=member_col.astype(np.int32),
        member_mech_p=np.asarray(lad.member_mech_p, dtype=f32),
        all_mech=(np.asarray(dem.all_mech, dtype=np.int64) + n_P).astype(np.int32),
        all_meas=np.asarray(dem.all_meas, dtype=np.int64),
        all_llr=np.log((1.0 - all_p) / all_p).astype(f32),
        **_maxima(round_ptr, member_ptr, member_mech_ptr, common_ptr),
        corr=corr,
        anti_round=np.asarray(lad.anti_round, dtype=np.int32),
        anti_mech=(np.asarray(lad.anti_mech, dtype=np.int64) + n_P).astype(np.int32),
        anti_p=np.asarray(lad.anti_p, dtype=f32),
        twin_pairs=twin_pairs_of(dem),
        det_check_type=(
            None
            if dem.det_check_type is None
            else np.asarray(dem.det_check_type, dtype=np.int8)
        ),
    )


def graph_of(
    ctx: FactorGraph | DemContext, loss_model: LossModel | None = None
) -> FactorGraph:
    """
    Give the factor graph of what an engine was given: a `FactorGraph` as it
    is, or a `DemContext`'s graph (`factor_graph`).

    Args:
        ctx: A `FactorGraph` or a `DemContext`.
        loss_model: The loss model for a `DemContext`; a graph keeps its own.

    Returns:
        The factor graph.

    Raises:
        ValueError: If the graph has anti-commons.

    """
    g = ctx if isinstance(ctx, FactorGraph) else factor_graph(ctx, loss_model)
    refuse_anti_commons(g)
    return g


def refuse_anti_commons(g: FactorGraph) -> None:
    """
    Refuse a graph with anti-common nodes for an engine: no kernel runs them,
    and one that ignored them would silently decode a different model.

    An anti-common is the hard common factor on its t node negated: its
    message to its mechanism is `hard_cond_to_mech(-lam_t, p)` and to its t
    node `-hard_cond_to_var(lam_e, p)` (`cpu/kernels/ladder_rules.h`).

    Raises:
        ValueError: If the graph has anti-commons.

    """
    if g.num_anti:
        raise ValueError(
            f"the factor graph has {g.num_anti} anti-common nodes, which no kernel "
            "runs yet: build its DEM without anti_commons to decode it"
        )


__all__ = ["FactorGraph", "factor_graph", "graph_of", "refuse_anti_commons"]
