"""
`WindowPlan`: a sliding-window decode, independent of the decoding stages.

The plan holds the windows, mechanism ownership, each window's graph and
context (`windows.context.restrict`), the kinds (`windows.kinds`), and each
window's steps: its input spans and what it commits (`window_commit`: its
logical flips and its imprint, `next_imprint`). `alg_decoder.problem
.window_problem` builds the plan; `alg_decoder.window.AlgWindowDecoder` builds
one decoder per kind's context and decodes through
`alg_decoder.window.decode_window`, which calls `window_commit`. The handover
`sigma' = sigma ^ H @ xi`, the ownership rule, and the mapping between a
window's mechanism order and its kind's live here only.
"""

from __future__ import annotations

import dataclasses
import functools
import os
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

from alg_decoder.dem_tools.windows.kinds import WindowKindMap, assign_kinds
from alg_decoder.dem_tools.windows.layout import UnitLayout

if TYPE_CHECKING:
    import stim

    from alg_decoder.dem_tools.context import DemContext

#: A template window's `(det, meas, imprint)` spans (`WindowPlan._spans`).
_Spans = tuple[tuple[int, int], tuple[int, int], tuple[int, int] | None]


#: The decoder's loss-model options a plan knows (the fields of
#: `alg_decoder.loss.loss_model.LossModel`, every one off by default).
LOSS_MODEL_OPTIONS = ("correlation_patches",)


def loss_model_options(model: Mapping[str, object] | None) -> dict[str, bool]:
    """
    The options of a decoder's loss model that are on.

    Args:
        model: The loss model's options dict (`LossModel.as_dict`), or None
            for the default model.

    Returns:
        `{option: True}` for each option on; `{}` for the default model.

    Raises:
        ValueError: On an unknown option.
        TypeError: On an option that is not a bool.

    """
    spec = dict(model or {})
    unknown = set(spec) - set(LOSS_MODEL_OPTIONS)
    if unknown:
        raise ValueError(
            f"unknown loss-model option(s) {sorted(unknown)}; known: "
            f"{sorted(LOSS_MODEL_OPTIONS)}"
        )
    for k, v in spec.items():
        if not isinstance(v, bool):
            raise TypeError(f"loss-model option {k} must be a bool, got {v!r}")
    return {k: True for k in LOSS_MODEL_OPTIONS if spec.get(k)}


#: The base LLR of every loss mechanism in a window graph's priors
#: (`_base_llr`): a placeholder no decoder reads, equal for all loss
#: mechanisms, so `windows.kinds` matches them by their rows alone. It equals
#: the decoder's frozen LLR (`alg_decoder.loss.masking.BIG_LLR`), which the DEM
#: tools do not import; the fingerprint hashes it.
LOSS_BASE_LLR = 20.0


def _base_llr(dem: DemContext) -> npt.NDArray[np.float32]:
    """
    A DEM's base LLRs, float32 `[n_mech]`: its Pauli LLRs, every loss
    mechanism at `LOSS_BASE_LLR`. The window graphs carry them as their
    mechanisms' priors (`windows.kinds` matches mechanisms by them), and the
    fingerprint hashes them.
    """
    loss = np.full(dem.num_mech_loss, LOSS_BASE_LLR, dtype=np.float32)
    return np.concatenate([np.asarray(dem.pauli_llr, dtype=np.float32), loss])


@dataclasses.dataclass(frozen=True)
class WindowStep:
    """
    Window `i` of the circuit being decoded and the template window that
    decodes it (`t == i`, `sd == sm == 0` on the plan's own circuit).

    Attributes:
        i: the window of the circuit being decoded.
        t: the template window that decodes it.
        sd: how many detectors later window `i` lies than window `t`.
        sm: how many measurements later window `i` lies than window `t`.

    """

    i: int
    t: int
    sd: int
    sm: int


@dataclasses.dataclass(frozen=True)
class WindowSpec:
    """
    Window `i` of the circuit being decoded, as a caller feeds it
    (`alg_decoder.window.window_inputs`). Ranges are `[start, stop)` in the
    decoded circuit.

    Attributes:
        i: the window of the circuit being decoded.
        kind: the kind whose cascade decodes it.
        det: its detector rows.
        meas: the measurements whose loss flags it reads; empty on a lossless
            plan.
        imprint: the rows its `next_imprint` covers, the next window's first
            `imprint_span` units; None for the last window. A caller checks
            they start where the next window's `det` does.

    """

    i: int
    kind: int
    det: tuple[int, int]
    meas: tuple[int, int]
    imprint: tuple[int, int] | None


class WindowPlan:
    """
    Windows, their graphs and contexts, and which kind decodes each.

    The windows are `layout`'s, checked against the circuit (with loss, every
    unit boundary must be a seam). The window of a mechanism's earliest detector
    commits it.

    Args:
        dem: the DEM's context.
        circuit_path: the circuit the DEM was built from, or its file; windows are
            cut at its measurements.
        layout: the units and windows over them.
        loss_model: the decoder's loss-model options (None: the default model).
        share_kinds: False builds one kind per window (the test reference).
        lost_readout: the loss DEM's `loss_dems.LOST_READOUT` model (None:
            lossless); a loss plan without it decodes only its own circuit.
        n_data: the circuit's data qubits, `[0, n_data)`; required with loss.

    Attributes:
        ctx: the DEM's context; `num_measurements` is 0 for a lossless DEM.
        loss_model: the decoder's loss-model options (`loss_model_options`).
        lost_readout: the lost-readout model (None: unknown, or lossless).
        circuit: the circuit (or its file).
        layout: the units and windows over them.
        commit_units: the layout's commit length, in units.
        buffer_units: the layout's buffer length, in units.
        target_windows: window count when decoding another circuit through this
            plan as template (`schedule`); None for its own circuit. Tests only.
        n_det_target: the DEM's detector count.
        n_meas_target: the DEM's measurement count.
        num_observables: the DEM's observable count.
        num_mech: the DEM's mechanism count.
        lossy: whether the context has loss mechanisms (reads loss flags).
        det_max: int64 `[n_det]`, each detector's latest measurement.
        windows: the windows, in order (`graphs.WindowSpan`).
        det_owner: the window committing each detector (by its latest measurement).
        owner: int32 `[n_mech]`, the window committing each mechanism.
        graphs: each window's graph.
        window_ctxs: each window's `DemContext`, in its local mechanism space.
        H: the DEM check matrix, uint8 CSR.
        commit_local: window-local positions of each window's committed mechanisms.
        kind_reps: the representative window of each kind.
        kind_maps: each window's map onto its kind's instance.
        spans: each window's input spans and imprint rows (`_spans`).

    Raises:
        ValueError: If a loss plan has no `n_data`, the measurement counts of
            circuit and context differ, or a layout or window check fails.

    """

    #: The committed-correction array's dtype.
    committed_dtype = np.int32

    def __init__(
        self,
        dem: DemContext,
        circuit_path: str | os.PathLike[str] | stim.Circuit,
        *,
        layout: UnitLayout,
        loss_model: dict[str, bool] | None = None,
        share_kinds: bool = True,
        lost_readout: str | None = None,
        n_data: int | None = None,
    ) -> None:
        from alg_decoder.dem_tools import circuit_meas as R
        from alg_decoder.dem_tools.windows import graphs as W
        from alg_decoder.dem_tools.windows.context import (
            assert_owned_groups_inferred,
            restrict,
        )

        self.lossy = bool(dem.num_mech_loss)
        # a lossless DEM reads no loss flag: its flags' axis is empty
        ctx = dem if self.lossy else dataclasses.replace(dem, num_measurements=0)
        self.ctx = ctx
        self.loss_model = loss_model_options(loss_model) or None
        self.lost_readout = lost_readout
        self.circuit = circuit_path
        self.layout = layout
        self.commit_units = int(layout.commit_units)
        self.buffer_units = int(layout.buffer_units)
        self.target_windows: int | None = None
        self.n_det_target = int(ctx.H_csr.shape[0])
        self.n_meas_target = int(ctx.num_measurements)
        self.num_observables = int(ctx.L_csr.shape[0])
        self.num_mech = int(ctx.num_mech)
        flat = R.flat_circuit(circuit_path)
        if self.lossy and n_data is None:
            raise ValueError(
                "a loss plan needs n_data, the circuit's data qubits (its circuit "
                "context's): the teleportation seams are read at them"
            )
        seams = R.seam_meas(flat, int(cast(int, n_data))) if self.lossy else None
        n_meas = R.n_measurements(flat)
        self.det_max = det_max = R.detector_max_meas(flat)
        if self.lossy and n_meas != ctx.num_measurements:
            raise ValueError(
                f"circuit has {n_meas} measurements, the DEM context has "
                f"{ctx.num_measurements}: the window layout and the DEM disagree "
                f"about the circuit, so window boundaries would land in the wrong "
                f"place"
            )

        self.windows = W.windows_of(layout, seams=seams, det_max=det_max, n_meas=n_meas)
        W.assert_commit_regions_tile(self.windows, n_meas)
        n_w = len(self.windows)
        bounds = np.asarray([w.commit[1] for w in self.windows])[:-1]
        self.det_owner = det_owner = W.window_of(bounds, det_max)
        self.owner = owner = W.earliest_detector_owner(
            ctx.H_csr.tocsc(), int(ctx.num_mech), det_owner, n_w
        )
        if self.lossy:
            W.assert_loss_meas_reach_owner(ctx, owner, self.windows)
        # No stage reads `graph.priors`, but `windows.kinds` matches mechanisms
        # by content, prior included: with zero priors, mechanisms alike in H
        # but different in prior would be paired.
        self.graphs = W.build_window_graphs(
            ctx.H_csr,
            ctx.L_csr,
            np.asarray(_base_llr(ctx), dtype=np.float64),
            owner,
            det_max,
            self.windows,
        )
        # Every mechanism committed by exactly one window whose graph holds it.
        W.assert_graphs_round_trip(self.graphs, ctx.H_csr, ctx.L_csr, owner)

        # Ladder inference covers every ladder the window sees, buffer
        # included, whoever commits it. A ladder split across a seam is
        # inferred by each window holding part of it, with mechanisms an
        # earlier window committed (`decided`) or a later one owns (`later`)
        # absent; each ladder mechanism must be committed by a window inferring
        # its wire (`assert_owned_groups_inferred`).
        self.window_ctxs = [
            restrict(ctx, g, decided=owner < g.spec.index, later=owner > g.spec.index)
            for g in self.graphs
        ]
        assert_owned_groups_inferred(ctx, self.window_ctxs, self.graphs)

        self.H = ctx.H_csr.astype(np.uint8)
        self.commit_local = [
            np.searchsorted(g.mechs, g.commit_mechs) for g in self.graphs
        ]
        self._commit_srcs: dict[int, npt.NDArray[np.int64]] = {}
        self._commit_cache: dict[
            int, tuple[sp.csr_matrix, npt.NDArray[np.int64], sp.csr_matrix]
        ] = {}
        self._loss_visible: dict[int, npt.NDArray[np.int64]] = {}
        self._commit_reads: dict[
            int, tuple[npt.NDArray[np.int64], sp.csr_matrix, sp.csr_matrix | None]
        ] = {}
        for g, loc in zip(self.graphs, self.commit_local):
            if not np.array_equal(g.mechs[loc], g.commit_mechs):
                raise ValueError(
                    f"window {g.spec.index}: commit_mechs is not a subset of cols"
                )

        # One instance per kind; `share_kinds=False` gives one per window, the
        # reference the shared path is tested against.
        self.kind_reps: list[int]
        self.kind_maps: list[WindowKindMap]
        if share_kinds:
            self.kind_reps, self.kind_maps = assign_kinds(self.graphs, self.window_ctxs)
        else:
            self.kind_reps = [g.spec.index for g in self.graphs]
            self.kind_maps = [
                WindowKindMap(g.spec.index, i, np.arange(g.H.shape[1]))
                for i, g in enumerate(self.graphs)
            ]
        self.spans = [self._spans(t) for t in range(len(self.graphs))]

    @functools.cached_property
    def kind_ctxs(self) -> list[DemContext]:
        """
        The context each kind's instance is built on: its representative's,
        with `L` restricted to the mechanisms the window commits.

        The stages read `L` only to vote, grouping converged candidates by
        logical coset. Near the open boundary, candidates can differ by chains
        on buffer mechanisms that are about to be discarded, so the vote is on
        the committed part. With one window every mechanism is committed and the
        batch decoder is reproduced. Lossless windows vote on their full `L`.
        """
        return [self._commit_L(r, self.window_ctxs[r]) for r in self.kind_reps]

    def _commit_L(self, r: int, wc: DemContext) -> DemContext:
        """
        Window `r`'s context with `L` restricted to the mechanisms it commits
        (`kind_ctxs`); a lossless window's as it is.
        """
        if not self.lossy:
            return wc
        keep = np.zeros(self.graphs[r].mechs.size)
        keep[self.commit_local[r]] = 1.0
        L = sp.csr_matrix(wc.L_csr @ sp.diags(keep))
        L.eliminate_zeros()
        return dataclasses.replace(wc, L_csr=L.astype(wc.L_csr.dtype))

    @functools.cached_property
    def circuit_shape(self) -> str:
        """
        The plan's circuit's shape (`stream.template_shape`), by which the
        streaming gate checks it as a template.
        """
        import stim

        from alg_decoder.dem_tools.windows.stream import template_shape

        c = self.circuit
        return template_shape(
            c if isinstance(c, stim.Circuit) else stim.Circuit.from_file(str(c))
        )

    @functools.cached_property
    def fingerprint(self) -> str:
        """
        A hash of what this plan decodes with: the DEM's H / L structure and
        base priors, the loss model, the windows' rows, mechanisms, commits
        and kinds, the Pauli and loss-model fields of each kind, and every
        window's measurement-keyed fields. Two plans decoding one stream in two
        processes must have equal fingerprints. Twin pairs are not hashed: they
        follow from H, L and the mechanisms.
        """
        import hashlib

        from alg_decoder.dem_tools.windows.kinds import (
            LOSS_MODEL_FIELDS,
            MEAS_KEYED_FIELDS,
            PAULI_FIELDS,
        )

        h = hashlib.sha256()

        def put(a: npt.ArrayLike) -> None:
            a = np.ascontiguousarray(a)
            h.update(f"{a.dtype}{a.shape}".encode())
            h.update(a.tobytes())

        for m in (self.ctx.H_csr, self.ctx.L_csr):
            put(m.indptr)
            put(m.indices)
        put(_base_llr(self.ctx))
        h.update(repr(sorted((self.loss_model or {}).items())).encode())
        put(np.asarray(self.kind_reps, dtype=np.int64))
        for g, km in zip(self.graphs, self.kind_maps, strict=True):
            for a in (g.rows, g.mechs, g.commit_mechs, km.perm):
                put(np.asarray(a, dtype=np.int64))
            put(np.asarray([km.kind], dtype=np.int64))
        for r in self.kind_reps:
            wc = self.window_ctxs[r]
            for f in PAULI_FIELDS + LOSS_MODEL_FIELDS:
                put(np.asarray(getattr(wc, f)))
        for wc in self.window_ctxs:
            for f in MEAS_KEYED_FIELDS:
                put(np.asarray(getattr(wc, f), dtype=np.int64))
        return h.hexdigest()[:16]

    # The window steps. A caller feeds each window its inputs (`window_specs`)
    # and takes back its commit (`window_commit`). `gather_loss` reads a
    # window's flags off the full-shot array instead.

    def schedule(
        self, n_windows: int | None = None
    ) -> tuple[list[WindowStep], int, int]:
        """
        The windows of the circuit being decoded: this plan's own
        (`n_windows=None`), or those of an `n_windows` circuit of the same
        family with this plan as its template (`windows.stream`). The template
        must be gated (`stream.check_shape`); the check is here so no path can
        stream through an unchecked one.

        Args:
            n_windows: the decoded circuit's window count; None: the plan's own
                circuit.

        Returns:
            `(steps, n_detectors, n_measurements)` of the circuit being
            decoded; `n_measurements` is 0 on a lossless plan streaming another
            circuit, which reads no loss flag.

        Raises:
            ValueError: If a loss plan streams without its `lost_readout`, the
                template is not gated, or `n_windows` is shorter than the
                template.

        """
        from alg_decoder.dem_tools.windows.stream import (
            check_shape,
            extend_window_starts,
            shifts,
            template_map,
            window_starts,
        )

        if n_windows is None:
            steps = [WindowStep(i, i, 0, 0) for i in range(len(self.graphs))]
            return steps, int(self.ctx.H_csr.shape[0]), int(self.ctx.num_measurements)
        if self.lossy and self.lost_readout is None:
            raise ValueError(
                "this loss plan does not say which lost-readout model its DEM "
                "was built under, so it cannot say whether its template is "
                "gated: build it with lost_readout= to stream through it"
            )
        check_shape(
            self.circuit_shape,
            self.commit_units,
            self.buffer_units,
            self.lost_readout if self.lossy else None,
            patched=bool((self.loss_model or {}).get("correlation_patches")),
        )
        eT, tmap = window_starts(self), template_map(self)
        if n_windows < tmap.n_template:
            raise ValueError(
                f"{n_windows} windows is shorter than the {tmap.n_template}-window "
                "template: no gate covers a template window shifted backwards"
            )
        eR = extend_window_starts(eT, tmap, n_windows)
        steps = []
        for i in range(n_windows):
            t = tmap.template_window(i, n_windows)
            steps.append(WindowStep(i, t, *shifts(eR, i, eT, t)))
        # a lossless circuit reads no loss flag, however many measurements it has
        return steps, int(eR.det[-1]), int(eR.meas[-1]) if self.lossy else 0

    def window_specs(self) -> list[WindowSpec]:
        """
        The windows of the circuit decoded (its own, or `target_windows`
        through this plan as a template), as a driver feeds them.

        Returns:
            Each window's kind, detector rows, the measurements whose loss
            flags it reads and the rows its `next_imprint` covers
            (`window_spec`), in order.

        """
        steps, _, _ = self.schedule(self.target_windows)
        return [self.window_spec(s) for s in steps]

    def loss_visible(self, t: int) -> npt.NDArray[np.int64]:
        """
        Template measurement indices whose loss flags window `t`'s masks read.

        These are its loss mechanisms' lost measurements and its wires' and
        all-round mechanisms' heralding measurements, restricted to those before
        the window's end.

        Args:
            t: the template window.

        Returns:
            The measurement indices, ascending; cached per window.

        """
        cache = self._loss_visible
        if t not in cache:
            wc = self.window_ctxs[t]
            m = np.unique(
                np.concatenate(
                    [
                        np.asarray(wc.mech_meas, dtype=np.int64),
                        np.asarray(wc.wire_meas, dtype=np.int64),
                        np.asarray(wc.all_meas, dtype=np.int64),
                    ]
                )
            )
            cache[t] = m[m < self.graphs[t].spec.window[1]]
        return cache[t]

    def gather_loss(
        self, step: WindowStep, meas_lost: npt.NDArray[Any]
    ) -> npt.NDArray[np.bool_]:
        """
        The loss flags window `step` can see and reads.

        Args:
            step: the window.
            meas_lost: `[n_shots, n_meas]`, the full shot's loss flags, True
                (nonzero) where a measurement was lost.

        Returns:
            bool `[n_shots, n]`, the flags of `loss_visible`, shifted to the
            decoded circuit.

        Raises:
            ValueError: If the window's flags fall outside `meas_lost`.

        """
        j = self.loss_visible(step.t) + step.sm
        if j.size and (j[0] < 0 or j[-1] >= meas_lost.shape[1]):
            raise ValueError(
                f"window {step.i}: its loss flags fall outside the circuit"
            )
        return np.asarray(meas_lost[:, j], dtype=bool)

    def window_kind(self, step: WindowStep) -> int:
        """
        The kind whose cascade decodes a window.

        Args:
            step: the window.

        Returns:
            The kind's index.

        """
        return self.kind_maps[step.t].kind

    def commit_bits(
        self, step: WindowStep, corr: npt.NDArray[Any]
    ) -> npt.NDArray[np.uint8]:
        """
        The bits window `step` commits, from its kind-order corrections.

        Args:
            step: the window.
            corr: `[n_shots, n_mech_window]`, the kind instance's corrections,
                in the kind's mechanism order.

        Returns:
            uint8 `[n_shots, n_commit]`, the committed mechanisms' bits.

        """
        src = self._commit_src(step.t)
        if src.size and int(src.min()) >= 0:
            return np.take(np.asarray(corr), src, axis=1).astype(np.uint8, copy=False)
        out = np.zeros((corr.shape[0], src.size), dtype=np.uint8)
        ok = src >= 0
        out[:, ok] = np.asarray(corr)[:, src[ok]].astype(np.uint8)
        return out

    def _commit_src(self, t: int) -> npt.NDArray[np.int64]:
        """
        The kind-order column holding each of window t's committed bits, -1
        where none maps to it, cached. Gathering these columns equals the
        scatter `local[:, perm] = corr` read at `commit_local` (last write wins
        on a repeated index in both).
        """
        if t not in self._commit_srcs:
            inv = np.full(self.window_ctxs[t].num_mech, -1, dtype=np.int64)
            perm = np.asarray(self.kind_maps[t].perm, dtype=np.int64)
            inv[perm] = np.arange(perm.size, dtype=np.int64)
            self._commit_srcs[t] = inv[self.commit_local[t]]
        return self._commit_srcs[t]

    def _spans(self, t: int) -> _Spans:
        """
        Template window `t`'s `(det, meas, imprint)` spans: its detector rows
        `[start, stop)`; the measurements whose loss flags it reads
        (`loss_visible`, which can start before its first unit); the rows of
        the next window's first `imprint_span` units (None for the last
        window). Refuses rows that are not one range, and a commit reaching
        past the imprint rows or the next window's commit region.
        """
        g = self.graphs[t]
        rows = np.asarray(g.rows)
        det = (int(rows[0]), int(rows[-1]) + 1)
        if not np.array_equal(rows, np.arange(*det)):
            raise ValueError(f"window {t}'s detectors are not one range of rows")
        meas = (0, 0)
        if self.lossy:
            m, end = self.loss_visible(t), int(g.spec.window[1])
            meas = (int(m[0]) if m.size else end, end)
        _lo, cm, _hi = self.layout.windows[t]
        n, ud = self.layout.n_units, self.layout.unit_detectors
        imprint: tuple[int, int] | None = None
        if cm < n:
            imprint = (int(ud[cm]), int(ud[min(cm + self.layout.imprint_span, n)]))
            touched = self._commit_maps(t)[1]
            if touched.size and int(touched[-1]) >= imprint[1]:
                raise ValueError(
                    f"window {t}'s commit reaches detector {int(touched[-1])}, past "
                    f"the next window's first {self.layout.imprint_span} unit(s) "
                    f"(rows {imprint[0]}..{imprint[1] - 1}): no imprint carries it"
                )
            # The imprint is applied to the next window only: a commit reaching
            # past that window's own commit end would also touch the window after.
            nxt_end = self.layout.windows[t + 1][1]
            if touched.size and int(touched[-1]) >= int(ud[nxt_end]):
                raise ValueError(
                    f"window {t}'s commit reaches detector {int(touched[-1])}, past "
                    f"the next window's commit end (detector {int(ud[nxt_end])}): "
                    "commit_units must be at least the imprint_span"
                )
        return det, meas, imprint

    def window_spec(self, step: WindowStep) -> WindowSpec:
        """
        A window's `WindowSpec`, in the decoded circuit's indices.

        Args:
            step: the window.

        Returns:
            Its spans shifted by `step.sd` / `step.sm` (its measurements not
            shifted on a lossless plan).

        """
        (d0, d1), (m0, m1), imprint = self.spans[step.t]
        sm = step.sm if self.lossy else 0
        return WindowSpec(
            i=step.i,
            kind=self.window_kind(step),
            det=(d0 + step.sd, d1 + step.sd),
            meas=(m0 + sm, m1 + sm),
            imprint=None
            if imprint is None
            else (imprint[0] + step.sd, imprint[1] + step.sd),
        )

    def window_commit(
        self,
        step: WindowStep,
        corrections: npt.NDArray[Any],
        *,
        entries: tuple[npt.ArrayLike, npt.ArrayLike, npt.ArrayLike] | None = None,
    ) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8] | None]:
        """
        What window `step`'s decode commits.

        Args:
            step: the window.
            corrections: `[n_shots, n_mech_window]`, the kind instance's
                corrections, in the kind's mechanism order.
            entries: `corrections`' nonzero entries where the decoder already
                has them, `(rows, columns, values)`: the commit is read off
                them and the array is not scanned.

        Returns:
            `(obs, next_imprint)`: the logical flips of what it commits, uint8
            `[n_shots, n_obs]`, and that commit on the next window's first
            `imprint_span` units, uint8 `[n_shots, width]` (None for the last
            window): the commit's detector values `H[:, commit] @ xi`, read on
            the rows the next window reads.

        """
        # A correction is almost all zeros: read the commit off its set entries,
        # not off the dense `[n_shots, n_commit]` bits.
        pos, lc_t, h_t = self._commit_read(step.t)
        corr = np.asarray(corrections)
        if entries is None:
            rows, cols = _set_entries(corr)
            values = corr[rows, cols]
        else:
            rows = np.asarray(entries[0], dtype=np.int64)
            cols = np.asarray(entries[1], dtype=np.int64)
            values = np.asarray(entries[2])
        at = pos[cols]
        keep = at >= 0
        rows, at = rows[keep], at[keep]
        bits = values[keep].astype(np.uint8).astype(np.int64)
        xi = sp.csr_matrix((bits, (rows, at)), shape=(corr.shape[0], lc_t.shape[0]))
        obs = ((xi @ lc_t).toarray() % 2).astype(np.uint8)
        imprint = self.spans[step.t][2]
        if imprint is None or h_t is None:
            return obs, None
        a, b = imprint
        _h, touched, _lc = self._commit_maps(step.t)
        nxt = np.zeros((corr.shape[0], b - a), dtype=np.uint8)
        nxt[:, touched[touched >= a] - a] = ((xi @ h_t).toarray() % 2).astype(np.uint8)
        return obs, nxt

    def _commit_read(
        self, t: int
    ) -> tuple[npt.NDArray[np.int64], sp.csr_matrix, sp.csr_matrix | None]:
        """
        What `window_commit` reads window t's commit with, cached: for each
        kind-order column the committed bit it holds (-1: none; `_commit_src`
        the other way round), `L` of the committed mechanisms transposed
        (`[n_commit, n_obs]`), and the rows of `H` its imprint reads, transposed
        (`[n_commit, rows]`; None for the last window).
        """
        if t not in self._commit_reads:
            src = self._commit_src(t)
            pos = np.full(np.asarray(self.kind_maps[t].perm).size, -1, dtype=np.int64)
            ok = src >= 0
            pos[src[ok]] = np.flatnonzero(ok)
            h, touched, lc = self._commit_maps(t)
            imprint = self.spans[t][2]
            h_t = None if imprint is None else sp.csr_matrix(h[touched >= imprint[0]].T)
            self._commit_reads[t] = (pos, sp.csr_matrix(lc.T), h_t)
        return self._commit_reads[t]

    def _commit_maps(
        self, t: int
    ) -> tuple[sp.csr_matrix, npt.NDArray[np.int64], sp.csr_matrix]:
        """(H rows touched by window t's commit, those rows' indices, L), cached."""
        cache = self._commit_cache
        if t not in cache:
            cols = self.graphs[t].commit_mechs
            hc = self.H[:, cols].tocsr()
            touched = np.unique(hc.nonzero()[0])
            cache[t] = (
                hc[touched].astype(np.int64),
                touched.astype(np.int64),
                self.ctx.L_csr[:, cols].astype(np.int64),
            )
        return cache[t]


def _set_entries(
    values: npt.NDArray[Any],
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """
    Where a mostly-zero 2-D array is set: `np.nonzero`'s rows and columns, in
    its order. The array is read a 64-bit word at a time (eight uint8 entries,
    two int32 ones: the cascade's corrections are int32), and only the entries
    of a nonzero word are looked at.
    """
    c = np.ascontiguousarray(values)
    size = c.dtype.itemsize
    if size not in (1, 2, 4, 8):
        rows, cols = np.nonzero(c)
        return rows.astype(np.int64), cols.astype(np.int64)
    per = 8 // size
    flat = c.reshape(-1)
    whole = flat.size - flat.size % per
    words = np.flatnonzero(flat[:whole].view(np.uint64))
    at = (words[:, None] * per + np.arange(per)).reshape(-1)
    at = np.concatenate([at[flat[at] != 0], whole + np.flatnonzero(flat[whole:])])
    rows, cols = np.divmod(at.astype(np.int64), max(int(c.shape[1]), 1))
    return rows, cols


__all__ = [
    "LOSS_MODEL_OPTIONS",
    "WindowPlan",
    "WindowSpec",
    "WindowStep",
    "loss_model_options",
]
