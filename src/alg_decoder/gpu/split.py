"""
One check type at a time: the graphs and the decoder of a `gpu_bp_split` stage.

A CSS code's detectors are of two check types; an X or Z fault fires detectors
of one type only, a Y fault both. The stage decodes each type's detectors alone
on a graph of their own (`one_type_graph`), with the same BP knobs, and accepts
a shot when both sides converge and their combined correction reproduces every
detector (`SplitTypes`: each column from the side it belongs to, the first
side's value on a column of both types).

A one-type graph keeps every row of the whole graph, so detector values, wires
and the kernels' row layout stay the whole graph's:

- the other type's rows are emptied, and their detector values zeroed;
- Pauli mechanisms with equal support on the kept rows are merged into one
  column, at the probability that an odd number of them fires (unmerged
  copies split BP's beliefs); those touching no kept row are dropped;
- the loss mechanisms and their copies stay, in order (the ladder is indexed
  by them), each global index shifted by the change in the Pauli count;
- the twins are derived again on the one-type graph (`derive_twin_pairs`).

A merged column's correction goes to one member: the likeliest of those
touching no detector of the other type where the class has one (so the two
sides add up to a correction of every detector). Classes are found by a hash
of the kept rows (two random 62-bit row keys summed, and the weight).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

from alg_decoder.dem_tools.context import derive_twin_pairs
from alg_decoder.loss.masking import FROZEN_THR

if TYPE_CHECKING:
    from alg_decoder.gpu.stage import Tier
    from alg_decoder.loss.graph import FactorGraph

#: The seed of the row keys that find the merged classes.
CLASS_SEED = 7


def merged_llr(
    pauli_llr: npt.ArrayLike, member: sp.csr_matrix
) -> npt.NDArray[np.float32]:
    """
    Merge Pauli LLRs by class: the LLR of an odd number of a class firing.

    Args:
        pauli_llr: `[n_shots, n_P]` the Pauli mechanisms' LLRs (any sign;
            a non-positive one is taken as a fair coin).
        member: `[n_P, k]` 0/1, the class of each Pauli mechanism (a row of
            zeros: dropped).

    Returns:
        float32 `[n_shots, k]`: `2 atanh(prod tanh(llr / 2))` over each class.

    """
    llr = np.asarray(pauli_llr, dtype=np.float64)
    t = np.log(np.tanh(np.clip(llr, 1e-12, 80.0) / 2.0))
    prod = np.exp(np.asarray(member.T @ t.T).T)
    out: npt.NDArray[np.float32] = (
        2.0 * np.arctanh(np.minimum(prod, 1.0 - 1e-15))
    ).astype(np.float32)
    return out


def own_pauli_llr(pauli_llr: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """
    Check Pauli LLRs that are not the graph's static ones before they are
    merged.

    A merged column's member is fixed at build, and a class of frozen members
    can merge to an LLR below `FROZEN_THR`, so a shot that froze a Pauli
    mechanism could have it set. The static LLRs hold none (`check_priors`).

    Args:
        pauli_llr: `[n_shots, n_P]` a caller's own Pauli LLRs.

    Returns:
        `pauli_llr`.

    Raises:
        ValueError: If one is frozen (at or above `FROZEN_THR`).

    """
    if (pauli_llr >= FROZEN_THR).any():
        raise ValueError(
            "a split stage takes no frozen Pauli prior: its merged columns and "
            "their members are fixed at build"
        )
    return pauli_llr


def set_entries(
    bits: npt.ArrayLike,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """
    Where a sparse uint8 array is set: `np.nonzero`'s rows and columns, in its
    order, found eight entries a word (a correction is almost all zeros).

    Args:
        bits: uint8 `[n, m]`.

    Returns:
        `(rows, columns)` of the nonzero entries, row by row.

    """
    c = np.ascontiguousarray(bits, dtype=np.uint8)
    flat = c.reshape(-1)
    whole = flat.size - flat.size % 8
    words = np.flatnonzero(flat[:whole].view(np.uint64))
    at = (words[:, None] * 8 + np.arange(8)).reshape(-1)
    at = np.concatenate([at[flat[at] != 0], whole + np.flatnonzero(flat[whole:])])
    rows, cols = np.divmod(at.astype(np.int64), max(int(c.shape[1]), 1))
    return rows, cols


class OneType(NamedTuple):
    """
    One check type's graph and how it maps to the whole graph's columns.

    Attributes:
        graph: the one-type factor graph (module docstring).
        keep: bool `[n_det]` the rows of that type.
        reps: int64 `[k]` each merged column's member in the whole graph.
        member: `[n_P, k]` 0/1 the class of each whole-graph Pauli column.
        base: float32 `[k]` the merged columns' LLRs from the whole graph's
            static Pauli LLRs.
        whole_base: float32 `[n_P]` those static Pauli LLRs.
        n_pauli: the whole graph's Pauli count.

    """

    graph: FactorGraph
    keep: npt.NDArray[np.bool_]
    reps: npt.NDArray[np.int64]
    member: sp.csr_matrix
    base: npt.NDArray[np.float32]
    whole_base: npt.NDArray[np.float32]
    n_pauli: int

    def llr(self, channel_llr: npt.ArrayLike) -> npt.NDArray[np.float32]:
        """
        Map a batch's per-shot LLRs (whole-graph columns) to this graph's.

        Args:
            channel_llr: float32 `[n_shots, n_mech]` on the whole graph.

        Returns:
            float32 `[n_shots, n_mech']` C-contiguous: the merged Pauli
            columns, then every loss column and copy unchanged.

        """
        c = np.asarray(channel_llr, dtype=np.float32)
        n_P = self.n_pauli
        # the static priors (every shot's, since masking changes loss columns
        # only) are merged once at build; a caller's own per shot
        if (c[:, :n_P] == self.whole_base[None, :]).all():
            pauli = np.broadcast_to(self.base, (c.shape[0], self.base.size))
        else:
            pauli = merged_llr(own_pauli_llr(c[:, :n_P]), self.member)
        return np.ascontiguousarray(
            np.concatenate([pauli, c[:, n_P:]], axis=1), dtype=np.float32
        )

    def expand(self, corr: npt.ArrayLike, n_mech: int) -> npt.NDArray[np.uint8]:
        """
        Put a correction on this graph back on the whole graph's columns.

        Args:
            corr: 0/1 `[n_shots, n_mech']`.
            n_mech: the whole graph's column count.

        Returns:
            uint8 `[n_shots, n_mech]`: a merged column on its member, every
            other Pauli column 0, the loss columns and copies as decoded.

        """
        c = np.asarray(corr, dtype=np.uint8)
        k = int(self.reps.size)
        out = np.zeros((c.shape[0], n_mech), dtype=np.uint8)
        out[:, self.reps] = c[:, :k]
        out[:, self.n_pauli :] = c[:, k:]
        return out


def one_type_graph(g: FactorGraph, keep: npt.ArrayLike) -> OneType:
    """
    Build one check type's graph from the whole graph (module docstring).

    Args:
        g: the whole factor graph.
        keep: bool `[n_det]` the rows of the type.

    Returns:
        The graph and its maps.

    Raises:
        ValueError: If the graph carries correlation patches, `keep` is not
            one entry per row, or no Pauli mechanism touches a kept row.

    """
    if g.corr is not None:
        raise ValueError("a one-type graph does not carry correlation patches")
    keep = np.asarray(keep, dtype=bool)
    H = sp.csr_matrix(g.H_csr)
    if keep.shape != (H.shape[0],):
        raise ValueError(f"keep has {keep.shape} entries, the graph {H.shape[0]} rows")
    n_P, n = int(g.num_mech_pauli), int(g.num_mech)
    hk = sp.csc_matrix(H.multiply(keep[:, None].astype(H.dtype)))
    hk.eliminate_zeros()
    hk.sort_indices()
    w = np.diff(hk.indptr)[:n_P]
    rng = np.random.default_rng(CLASS_SEED)
    r1 = rng.integers(1, 2**62, size=hk.shape[0], dtype=np.int64)
    r2 = rng.integers(1, 2**62, size=hk.shape[0], dtype=np.int64)
    e = slice(0, int(hk.indptr[n_P]))
    cols = np.repeat(np.arange(n_P), w)
    h1, h2 = np.zeros(n_P, dtype=np.int64), np.zeros(n_P, dtype=np.int64)
    np.add.at(h1, cols, r1[hk.indices[e]])
    np.add.at(h2, cols, r2[hk.indices[e]])
    live = np.flatnonzero(w > 0)
    if not live.size:
        raise ValueError(
            f"no Pauli mechanism touches one of the {int(keep.sum())} kept rows: "
            "a one-type graph needs detectors of its check type"
        )
    _, cls = np.unique(
        np.stack([h1[live], h2[live], w[live]], axis=1), axis=0, return_inverse=True
    )
    cls = np.asarray(cls).ravel()
    k = int(cls.max()) + 1
    base_p = np.asarray(g.channel_llr_base[:n_P], dtype=np.float32)
    member = sp.csr_matrix(
        (np.ones(live.size), (live, cls)), shape=(n_P, k), dtype=np.float64
    )
    base = merged_llr(base_p[None, :], member)[0]
    # a class's member: one touching no row of the other type where it has one,
    # the likeliest (the lowest LLR) of those
    pure = (np.diff(H.tocsc().indptr)[:n_P] == w)[live]
    order = np.lexsort((base_p[live], ~pure, cls))
    first = order[np.r_[True, np.diff(cls[order]) > 0]]
    reps = live[first].astype(np.int64)
    L = sp.csc_matrix(g.L_csr)
    H2 = sp.hstack([hk[:, reps], hk[:, n_P:]], format="csr").astype(np.uint8)
    L2 = sp.hstack([L[:, reps], L[:, n_P:]], format="csr").astype(np.uint8)
    delta = k - n_P

    def shift(a: npt.NDArray[Any]) -> npt.NDArray[Any]:
        a = np.asarray(a)
        if a.size and int(a.min()) < n_P:
            raise ValueError("a ladder index names a Pauli column")
        return (a + delta).astype(a.dtype)

    n_dem2 = int(g.num_mech_dem) + delta
    twins = derive_twin_pairs(
        SimpleNamespace(  # type: ignore[arg-type]
            num_mech_pauli=k,
            num_mech=n_dem2,
            H_csr=H2[:, :n_dem2].tocsr(),
            L_csr=L2[:, :n_dem2].tocsr(),
        )
    )
    g2 = dataclasses.replace(
        g,
        num_mech_pauli=k,
        num_mech=k + (n - n_P),
        H_csr=H2,
        L_csr=L2,
        copy_of=shift(g.copy_of),
        channel_llr_base=np.concatenate(
            [base, np.asarray(g.channel_llr_base[n_P:], dtype=np.float32)]
        ).astype(np.float32),
        common_mech=shift(g.common_mech),
        member_mechs=shift(g.member_mechs),
        all_mech=shift(g.all_mech),
        twin_pairs=twins,
    )
    return OneType(g2, keep, reps, member, base, base_p, n_P)


def pair_graph(g: FactorGraph) -> tuple[sp.csr_matrix, int]:
    """
    Give the graph a `gpu_bp_split` stage decodes, for its cost
    (`schedule_cost.cascade_costs`): its two check types' graphs
    (`one_type_graph`, type 1 then type 0) side by side, and their most rounds.

    The cost layers this matrix's rows as one graph's, where each side layers
    its own: an approximation where a layer does not fit the device.

    Args:
        g: the whole graph, with its detectors' check types.

    Returns:
        `(block-diagonal check matrix, max_rounds)`.

    Raises:
        ValueError: If the graph has no check types.

    """
    if g.det_check_type is None:
        raise ValueError("the graph has no detector check types")
    t = np.asarray(g.det_check_type)
    sides = [one_type_graph(g, t == k).graph for k in (1, 0)]
    H = sp.block_diag([s.H_csr for s in sides], format="csr")
    return H, max(int(s.max_rounds) for s in sides)


def _column_rows(H: sp.spmatrix) -> npt.NDArray[np.int32] | None:
    """
    Give each column's rows as a padded table, for a syndrome read off a
    correction's set entries on the card.

    Args:
        H: `[n_det, n_mech]` a check matrix.

    Returns:
        int32 `[n_mech, max column weight]`, each column's rows ascending,
        padded with `n_det` (a dump row); None where H holds an entry other
        than one, whose syndrome the table cannot give.

    """
    cols = sp.csc_matrix(H, dtype=np.int64)
    cols.sum_duplicates()
    cols.eliminate_zeros()
    if cols.nnz and not (cols.data == 1).all():
        return None
    n_det, n_mech = (int(x) for x in cols.shape)
    weight = np.diff(cols.indptr)
    table = np.full((n_mech, max(int(weight.max(initial=0)), 1)), n_det, np.int32)
    at = np.arange(cols.nnz) - np.repeat(cols.indptr[:-1], weight)
    table[np.repeat(np.arange(n_mech), weight), at] = cols.indices
    return table


def _later_iters(
    iters: npt.NDArray[np.int32] | None, out: dict[str, Any]
) -> npt.NDArray[np.int32] | None:
    """Fold a side's "accept_iters" into the later side's (None: a side has none)."""
    it = out.get("accept_iters")
    if it is None or iters is None:
        return None
    return np.maximum(iters, np.asarray(it, dtype=np.int32))


class SplitTypes:
    """
    Two one-type decoders as one decoder of the whole graph (module docstring).

    Where both sides take device priors (`_on_card`), a batch's priors, the
    sides' corrections, their set entries and the combined correction's
    syndrome stay on the card, and only the entries and the flags are
    downloaded (`run`); any other pair of sides runs on the host.

    Args:
        sides: (decoder, its `OneType`) for each check type; a column of both
            types takes the FIRST side's value.
        H: the whole graph's check matrix, `[n_det, n_mech]`.

    Attributes:
        sides, H: as given; H as int64 CSR.
        take: per side, bool `[n_mech]` the columns touching its rows.
        device_syndrome: whether the card path reads the syndrome on the
            card (H holds only ones).

    """

    def __init__(self, sides: Sequence[tuple[Tier, OneType]], H: sp.spmatrix) -> None:
        self.sides = list(sides)
        self.H = sp.csr_matrix(H, dtype=np.int64)
        # a correction's syndrome from its set columns alone: H's columns as rows
        self._Ht = sp.csr_matrix(self.H.T)
        cols = sp.csc_matrix(H)
        n_mech = int(self.H.shape[1])
        self.take = []
        # per side, for each column of its graph: the whole graph's column its
        # value goes to, -1 where the column is not this side's to set
        self._to_whole: list[npt.NDArray[np.int64]] = []
        #: whether both sides take device priors (None: not asked yet), the
        #: whole graph's static Pauli row on the card (`_static_on_device`)
        #: and each side's merged one (`_llr_on_device`)
        self._card: bool | None = None
        self._whole_base: Any = None
        self._static: dict[int, Any] = {}
        # one static test serves both sides: they merge the same whole row
        first = self.sides[0][1]
        assert all(
            ot.n_pauli == first.n_pauli
            and np.array_equal(ot.whole_base, first.whole_base)
            for _, ot in self.sides
        ), "the sides are of one whole graph"
        done = np.zeros(n_mech, dtype=bool)
        for _, ot in self.sides:
            rows = sp.csc_matrix(cols.multiply(ot.keep[:, None].astype(cols.dtype)))
            rows.eliminate_zeros()
            take = np.diff(rows.indptr) > 0
            self.take.append(take)
            loss = np.arange(ot.n_pauli, n_mech, dtype=np.int64)
            dst = np.concatenate([ot.reps, loss])
            self._to_whole.append(np.where((take & ~done)[dst], dst, -1))
            done |= take
        self._to_whole_d: dict[int, Any] = {}  # `_entries_on_device`
        self._col_rows = _column_rows(self.H)
        #: whether the card path reads the syndrome on the card: H holds only
        #: ones (else the scipy product, on the downloaded entries)
        self.device_syndrome = self._col_rows is not None
        self._col_rows_d: Any = None  # `_parity_ok_on_device`

    def run(
        self,
        det_values: npt.ArrayLike,
        channel_llr: npt.ArrayLike | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """
        Decode each check type alone, then accept where both converged and the
        combined correction reproduces every detector.

        Args:
            det_values: uint8 `[n_shots, n_det]`.
            channel_llr: float32 `[n_shots, n_mech]` on the whole graph.
            **kwargs: passed to both sides (the wire activity).

        Returns:
            "converged", "correction" (uint8 `[n_shots, n_mech]`),
            "set_entries" (the correction's nonzero entries: their shots,
            their columns and their values) and, where both sides' decoders
            report one, "accept_iters" (the later side's; -1 where not
            accepted).

        Raises:
            ValueError: If `channel_llr` is None.

        """
        if channel_llr is None:
            raise ValueError("a split stage needs the per-shot channel_llr")
        det = np.asarray(det_values, dtype=np.uint8)
        # the corrections are sparse: each side's set entries go to the whole
        # graph's columns that are its to set, and the syndrome is read off them
        if self._on_card():
            return self._run_on_card(det, channel_llr, kwargs)
        n_shots = int(det.shape[0])
        conv = np.ones(n_shots, dtype=bool)
        iters: npt.NDArray[np.int32] | None = np.zeros(n_shots, dtype=np.int32)
        shots, mechs, bits = [], [], []
        for (tier, ot), to_whole in zip(self.sides, self._to_whole):
            out = tier.run(det * ot.keep[None, :], ot.llr(channel_llr), **kwargs)
            conv &= np.asarray(out["converged"], dtype=bool)
            c = np.asarray(out["correction"], dtype=np.uint8)
            r, j = set_entries(c)
            col = to_whole[j]
            own = col >= 0
            r, j, col = r[own], j[own], col[own]
            shots.append(r)
            mechs.append(col)
            bits.append(c[r, j])
            iters = _later_iters(iters, out)
        rows, cols = np.concatenate(shots), np.concatenate(mechs)
        values = np.concatenate(bits)
        conv &= self._parity_ok(det, rows, cols, values)
        return self._result(conv, iters, rows, cols, values)

    def _run_on_card(
        self, det: npt.NDArray[np.uint8], channel_llr: Any, kwargs: dict[str, Any]
    ) -> dict[str, Any]:
        """
        `run` where both sides take device priors: priors, corrections, set
        entries and (with `device_syndrome`) the combined syndrome stay on the
        card; the entries and flags are downloaded once at the end.

        Args:
            det: uint8 `[n_shots, n_det]`.
            channel_llr: float32 `[n_shots, n_mech]`, host or cupy.
            kwargs: passed to both sides.

        Returns:
            `run`'s dict.

        """
        import cupy as cp

        n_shots = int(det.shape[0])
        conv = np.ones(n_shots, dtype=bool)
        iters: npt.NDArray[np.int32] | None = np.zeros(n_shots, dtype=np.int32)
        whole = self._upload(channel_llr)
        static = self._static_on_device(whole)
        parts = []
        for side, (tier, ot) in enumerate(self.sides):
            llr = self._llr_on_device(side, whole, static)
            out = tier.run(
                det * ot.keep[None, :], llr, device_correction=True, **kwargs
            )
            conv &= np.asarray(out["converged"], dtype=bool)
            parts.append(self._entries_on_device(side, out["correction"]))
            iters = _later_iters(iters, out)
        rows, cols, vals = (cp.concatenate([p[i] for p in parts]) for i in range(3))
        if self.device_syndrome:
            ok_d = self._parity_ok_on_device(cp.asarray(det), rows, cols, vals)
        packed = cp.asnumpy(cp.stack([rows, cols, vals.astype(cp.int64)]))
        rows_h, cols_h = packed[0], packed[1]
        vals_h = packed[2].astype(np.uint8)
        if self.device_syndrome:
            conv &= cp.asnumpy(ok_d)
        else:
            conv &= self._parity_ok(det, rows_h, cols_h, vals_h)
        return self._result(conv, iters, rows_h, cols_h, vals_h)

    def _entries_on_device(self, side: int, corr: Any) -> tuple[Any, Any, Any]:
        """
        A side's set entries that are its to set, on the card.

        Args:
            side: the side's index in `sides`.
            corr: cupy uint8 `[n_shots, n_mech']` its correction.

        Returns:
            cupy `(rows, whole-graph columns, values)`, int64, int64, uint8,
            in `np.nonzero`'s order (row-major, columns ascending), as
            `set_entries` lists them on the host.

        """
        import cupy as cp

        if side not in self._to_whole_d:
            self._to_whole_d[side] = cp.asarray(self._to_whole[side])
        r, j = cp.nonzero(corr)
        col = self._to_whole_d[side][j]
        own = col >= 0
        r, j, col = r[own], j[own], col[own]
        return r.astype(cp.int64), col, corr[r, j]

    def _parity_ok(
        self,
        det: npt.NDArray[np.uint8],
        rows: npt.NDArray[np.int64],
        cols: npt.NDArray[np.int64],
        values: npt.NDArray[np.uint8],
    ) -> npt.NDArray[np.bool_]:
        """Whether the combined correction's syndrome is each shot's detectors."""
        n_shots, n_mech = int(det.shape[0]), int(self.H.shape[1])
        set_bits = sp.csr_matrix(
            (values.astype(np.int64), (rows, cols)), shape=(n_shots, n_mech)
        )
        syn = (set_bits @ self._Ht).toarray() % 2
        return cast("npt.NDArray[np.bool_]", (syn == det).all(axis=1))

    def _parity_ok_on_device(self, det: Any, rows: Any, cols: Any, vals: Any) -> Any:
        """
        `_parity_ok` on the card, in integers: each set entry adds its value
        to the rows of its column (`_col_rows`, padded to a dump row).

        Args:
            det: cupy uint8 `[n_shots, n_det]`.
            rows, cols, vals: cupy the set entries (`_entries_on_device`).

        Returns:
            cupy bool `[n_shots]`.

        """
        import cupy as cp

        if self._col_rows_d is None:
            self._col_rows_d = cp.asarray(self._col_rows)
        n_shots, n_det = int(det.shape[0]), int(det.shape[1])
        hit = self._col_rows_d[cols]  # [n_entries, width], n_det for a pad
        shot = cp.broadcast_to(rows[:, None], hit.shape)
        add = cp.broadcast_to(vals.astype(cp.int32)[:, None], hit.shape)
        syn = cp.zeros((n_shots, n_det + 1), dtype=cp.int32)
        # an integer scatter-add: its sum does not depend on the order
        cp.add.at(syn, (shot.ravel(), hit.ravel()), add.ravel())
        return ((syn[:, :n_det] % 2) == det).all(axis=1)

    def _result(
        self,
        conv: npt.NDArray[np.bool_],
        iters: npt.NDArray[np.int32] | None,
        rows: npt.NDArray[np.int64],
        cols: npt.NDArray[np.int64],
        values: npt.NDArray[np.uint8],
    ) -> dict[str, Any]:
        """`run`'s dict, the dense correction written from the set entries."""
        corr = np.zeros((int(conv.size), int(self.H.shape[1])), dtype=np.uint8)
        corr[rows, cols] = values
        # "set_entries": where `correction` is set and its values there, so
        # what reads it next need not scan it (`GpuStage.run`, the commit)
        res: dict[str, Any] = {
            "converged": conv,
            "correction": corr,
            "set_entries": (rows, cols, values),
        }
        if iters is not None:
            res["accept_iters"] = np.where(conv, iters, -1).astype(np.int32)
        return res

    def _on_card(self) -> bool:
        """Whether every side's decoder takes its priors as a cupy array."""
        if self._card is None:
            from alg_decoder.gpu.stage import device_priors

            self._card = all(device_priors(tier) for tier, _ in self.sides)
        return self._card

    @staticmethod
    def _upload(channel_llr: npt.ArrayLike) -> Any:
        """A batch's priors as a C-contiguous float32 cupy array."""
        import cupy as cp

        if isinstance(channel_llr, cp.ndarray):
            return cp.ascontiguousarray(channel_llr, dtype=cp.float32)
        return cp.asarray(np.ascontiguousarray(channel_llr, dtype=np.float32))

    def _static_on_device(self, whole: Any) -> bool:
        """
        Whether every shot's Pauli priors are the whole graph's static ones:
        the test `OneType.llr` makes, made once a batch on the card (both
        sides compare the same columns against the same row).

        Args:
            whole: cupy float32 `[n_shots, n_mech]` on the whole graph.

        Returns:
            True where `whole[:, :n_P]` equals the static row on every shot.

        """
        import cupy as cp

        if self._whole_base is None:
            ot = self.sides[0][1]
            self._whole_base = cp.asarray(ot.whole_base)
        n_P = int(self._whole_base.size)
        return bool((whole[:, :n_P] == self._whole_base[None, :]).all())

    def _llr_on_device(self, side: int, whole: Any, static: bool) -> Any:
        """
        `OneType.llr` of side `side` on priors that are on the card.

        Args:
            side: the side's index in `sides`.
            whole: cupy float32 `[n_shots, n_mech]` on the whole graph.
            static: `_static_on_device(whole)`.

        Returns:
            cupy float32 `[n_shots, n_mech']` C-contiguous: `OneType.llr`'s
            array. The merged Pauli columns are the build's where every
            shot's static priors are (`static`); a caller's own go through
            the host function, which refuses a frozen one (`own_pauli_llr`).

        """
        import cupy as cp

        ot = self.sides[side][1]
        if side not in self._static:
            self._static[side] = cp.asarray(ot.base)
        base = self._static[side]
        n_shots, n_P = int(whole.shape[0]), ot.n_pauli
        out = cp.empty(
            (n_shots, int(ot.base.size) + int(whole.shape[1]) - n_P), cp.float32
        )
        if static:
            out[:, : ot.base.size] = base[None, :]
        else:
            own = own_pauli_llr(cp.asnumpy(whole[:, :n_P]))
            host = merged_llr(own, ot.member)
            out[:, : ot.base.size] = cp.asarray(host)
        out[:, ot.base.size :] = whole[:, n_P:]
        return out

    def __getattr__(self, name: str) -> Any:
        # the work (lane iterations, edges, merges) is both sides'; any other
        # attribute the first side's, so `n` is its one-type graph's
        if name in ("cost_lane_iters", "cost_real_lane_iters", "E"):
            return sum(int(getattr(t, name, 0)) for t, _ in self.sides)
        if name == "merges":
            # absent where no side soft-merges, as on a plain decoder
            counts = [int(getattr(t, name)) for t, _ in self.sides if hasattr(t, name)]
            if not counts:
                raise AttributeError(name)
            return sum(counts)
        return getattr(self.sides[0][0], name)


__all__ = [
    "CLASS_SEED",
    "OneType",
    "SplitTypes",
    "merged_llr",
    "one_type_graph",
    "own_pauli_llr",
    "pair_graph",
    "set_entries",
]
