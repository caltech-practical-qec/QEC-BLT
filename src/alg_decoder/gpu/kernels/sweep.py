"""
The ladder sweep on the GPU.

`LadderSweepGpu` holds a decoder's factor graph on the device and emits the
sweep's kernels (`cuda/sweep.cuh`) into BP's and Relay-BP's captured graphs,
with the mechanisms a stage turns on (`sources.SWEEP_MECHANISMS`: the soft
merge, `sweep_soft.py`; correlation patches, `sweep_patch.py`). Wires of two
or more rounds run in the chain kernel, one-round wires in the one-round
kernel. A shot's activity is one mask over the wires, `wire_active [n_wire,
n_lanes]`.

The sweep runs inside the captured graph because the alternation of loss and
check updates within each iteration produces the ladder's gain, and a captured
graph has no host callback between iterations. The launches are graph-safe:
fixed geometry, one thread per `(wire, shot)`, masking by early return.
"""

from __future__ import annotations

from collections.abc import Iterable
from types import ModuleType
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import numpy.typing as npt

from alg_decoder.contract import check_gpu_widths
from alg_decoder.gpu.kernels.sources import (
    SWEEP_LLR_MAX,
    SweepWidths,
    sweep_kernel_names,
    sweep_mechanisms,
    sweep_source,
)

if TYPE_CHECKING:
    import cupy as cp

    from alg_decoder.gpu.kernels.quant import SweepQuant
    from alg_decoder.gpu.kernels.sweep_patch import PatchPlan

    class SweepGraph(Protocol):
        """
        What the sweep reads of a `loss.graph.FactorGraph`.

        A protocol, because this package may not import `loss`.
        """

        @property
        def num_mech(self) -> int: ...

        @property
        def num_mech_pauli(self) -> int: ...

        @property
        def cond_llr(self) -> npt.NDArray[np.float32]: ...

        @property
        def round_ptr(self) -> npt.NDArray[np.int32]: ...

        @property
        def round_P(self) -> npt.NDArray[np.float32]: ...

        @property
        def round_p_empty(self) -> npt.NDArray[np.float32]: ...

        @property
        def common_ptr(self) -> npt.NDArray[np.int32]: ...

        @property
        def common_mech(self) -> npt.NDArray[np.int32]: ...

        @property
        def common_p(self) -> npt.NDArray[np.float32]: ...

        @property
        def member_ptr(self) -> npt.NDArray[np.int32]: ...

        @property
        def member_p(self) -> npt.NDArray[np.float32]: ...

        @property
        def member_mech_ptr(self) -> npt.NDArray[np.int32]: ...

        @property
        def member_mechs(self) -> npt.NDArray[np.int32]: ...

        @property
        def member_mech_p(self) -> npt.NDArray[np.float32]: ...

        @property
        def corr(self) -> PatchPlan | None: ...


#: The graph's CSR arrays the kernels take, in their argument order, and the
#: device dtype of each (`cuda/sweep.cuh` SWEEP_ARGS).
GRAPH_ARRAYS: dict[str, str] = {
    "round_ptr": "int32",
    "round_P": "float32",
    "round_p_empty": "float32",
    "common_ptr": "int32",
    "common_mech": "int32",
    "common_p": "float32",
    "member_ptr": "int32",
    "member_p": "float32",
    "member_mech_ptr": "int32",
    "member_mechs": "int32",
    "member_mech_p": "float32",
}


def mechanism(name: str) -> ModuleType:
    """
    Return the module holding mechanism `name`'s device state.

    Imported by an import statement, not a computed name, so that a scan of
    import statements sees every module a decode can load.

    Args:
        name: a name of `sources.SWEEP_MECHANISMS`.

    Returns:
        `sweep_soft` or `sweep_patch`.

    Raises:
        ValueError: If `name` is not a known mechanism.

    """
    from alg_decoder.gpu.kernels import sweep_patch, sweep_soft

    (name,) = sweep_mechanisms((name,))
    return {"soft": sweep_soft, "patch": sweep_patch}[name]


def wire_kinds(
    round_ptr: npt.ArrayLike,
    member_ptr: npt.ArrayLike,
    atom_ptr: npt.ArrayLike | None = None,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]]:
    """
    Split a graph's wires into the two kernels' lists.

    Args:
        round_ptr: int `[n_wire + 1]` each wire's rounds.
        member_ptr: int `[n_round + 1]` each round's members.
        atom_ptr: int `[n_wire + 1]` each wire's correlation atoms (the
            pairs' `atom_ptr`), or None without correlation.

    Returns:
        `(chain_ids, one_ids)`: int32 the wires of two or more rounds; int32
        the wires of one round with a member or, with correlation, an atom
        (a memberless wire's location variable is its pairs'). A wire with
        neither sends nothing and is in neither list.

    """
    rp = np.asarray(round_ptr, dtype=np.int64)
    mp = np.asarray(member_ptr, dtype=np.int64)
    n_rounds = np.diff(rp)
    one = np.flatnonzero(n_rounds == 1)
    keep = mp[rp[one] + 1] > mp[rp[one]]
    if atom_ptr is not None:
        keep |= np.diff(np.asarray(atom_ptr, dtype=np.int64))[one] > 0
    return (
        np.flatnonzero(n_rounds >= 2).astype(np.int32),
        one[keep].astype(np.int32),
    )


def sweep_widths(
    round_ptr: npt.ArrayLike,
    member_ptr: npt.ArrayLike,
    member_mech_ptr: npt.ArrayLike,
    chain_ids: npt.ArrayLike,
    one_ids: npt.ArrayLike,
) -> SweepWidths:
    """
    Find the widths a graph's sweep compiles to: its maxima, by kind of wire.

    Args:
        round_ptr: int `[n_wire + 1]` each wire's rounds.
        member_ptr: int `[n_round + 1]` each round's members.
        member_mech_ptr: int `[n_member + 1]` each member's mechanisms.
        chain_ids: the chain kernel's wires (`wire_kinds`).
        one_ids: the one-round kernel's wires.

    Returns:
        The widths, each at least what a C array needs (2 rounds, 1 entry).

    """
    rp = np.asarray(round_ptr, dtype=np.int64)
    members = np.diff(np.asarray(member_ptr, dtype=np.int64))
    chain, one = np.asarray(chain_ids, np.int64), np.asarray(one_ids, np.int64)
    chain_rounds = np.concatenate(
        [np.arange(rp[w], rp[w + 1]) for w in chain] or [np.zeros(0, np.int64)]
    )
    return SweepWidths(
        max_rounds=max(int(np.diff(rp)[chain].max(initial=0)), 2),
        chain_members=max(int(members[chain_rounds].max(initial=0)), 1),
        one_members=max(int(members[rp[one]].max(initial=0)), 1),
        max_dummy=max(int(np.diff(np.asarray(member_mech_ptr)).max(initial=0)), 1),
    )


def build_module(
    widths: SweepWidths,
    mechanisms: Iterable[str] = (),
    *,
    frozen_thr: float,
    quant: SweepQuant | None = None,
) -> Any:
    """
    Compile the sweep module (`sources.sweep_source`).

    The widths are compile-time constants so the per-thread arrays are sized
    to the graph rather than to a worst-case bound.

    Args:
        widths: the graph's widths (`sweep_widths`).
        mechanisms: names of `sources.SWEEP_MECHANISMS` to compile in.
        frozen_thr: the freeze threshold: a prior below it is live.
        quant: the sweep in fixed point (`sources.sweep_source`); None: float.

    Returns:
        The compiled `cupy.RawModule`.

    """
    import cupy as cp

    return cp.RawModule(
        code=sweep_source(widths, mechanisms, frozen_thr=frozen_thr, quant=quant)
    )


def upload(a: npt.ArrayLike, dtype: Any) -> cp.ndarray:
    """
    Put `a`, flattened, on the device.

    An empty array uploads as one zero: a kernel argument must point at
    memory, and the kernels read no entry of an empty table.

    Args:
        a: host array, any shape.
        dtype: device dtype (a cupy dtype).

    Returns:
        The 1-D device array.

    """
    import cupy as cp

    a = np.asarray(a).reshape(-1)
    return cp.asarray(a if a.size else np.zeros(1, a.dtype), dtype=dtype)


class SweepState:
    """
    A mechanism's device state on one sweeper, and what it adds to a launch.

    The defaults add nothing; a mechanism overrides what it uses.
    """

    def bind(self, mod: Any) -> None:
        """
        Take the mechanism's own kernels from the sweeper's compiled module.

        Args:
            mod: the sweeper's `cupy.RawModule`.

        """

    def ensure(self, n_lanes: int) -> Any:
        """
        Allocate width `n_lanes`'s per-lane state on first use; outside
        capture.

        Args:
            n_lanes: batch width.

        Returns:
            The width's state; None for a mechanism that keeps none.

        """

    def drop(self, n_lanes: int) -> None:
        """
        Free width `n_lanes`'s state (the sweeper's `drop_batch`).

        Args:
            n_lanes: batch width.

        """

    def set_active(self, wire_active: npt.NDArray[np.uint8], n_lanes: int) -> None:
        """
        Take a batch's activity, before a graph launch.

        Args:
            wire_active: uint8 `[n_wire, n_lanes]`, nonzero where a wire is
                lost.
            n_lanes: batch width.

        """

    def permute(self, old_B: int, new_B: int, order_d: cp.ndarray) -> None:
        """
        Carry the per-lane state through the relay's rebatch.

        Args:
            old_B: width the lanes leave.
            new_B: width the lanes move to.
            order_d: int `[new_B]` on the device: lane `i` of the new width is
                lane `order_d[i]` of the old.

        """

    def chain_args(self, n_lanes: int) -> tuple[Any, ...]:
        """
        Return the arguments the chain kernel takes after the plain ones.

        Args:
            n_lanes: batch width.

        Returns:
            The kernel arguments; none by default.

        """
        return ()

    def one_args(self, n_lanes: int) -> tuple[Any, ...]:
        """
        Return the arguments the one-round kernel takes after the plain ones.

        Args:
            n_lanes: batch width.

        Returns:
            The kernel arguments; none by default.

        """
        return ()

    def before(self, n_lanes: int, gy: int, bw: int) -> None:
        """
        Record the launches that go before the sweep (graph-capture safe).

        Args:
            n_lanes: batch width.
            gy: the sweep's grid height, lanes in blocks of `bw`.
            bw: the sweep's block width.

        """

    def after(self, n_lanes: int) -> None:
        """
        Record the launches that go after the sweep (graph-capture safe).

        Args:
            n_lanes: batch width.

        """


class LadderSweepGpu:
    """
    A decoder's factor graph on the device and the sweep's two launches.

    The BP and relay stages call `emit` inside graph capture. The module
    compiles the mechanisms that are on: correlation patches when the graph
    carries correlated pairs (`corr`), the soft merge after `enable_soft`.

    Args:
        graph: the decoder's factor graph (`loss.graph.FactorGraph`).
        blend_alpha: weight of the inferred loss prior against `cond_llr` (1: it alone).
        bw: block width of the sweep's kernels.
        max_out: ceiling of what the sweep writes into a prior; the stages
            pass `LADDER_MAX_OUT`, below the freeze threshold.
        frozen_thr: the freeze threshold (`loss.masking.FROZEN_THR`).
        quant: fixed-point sweep; None for float.

    Raises:
        ValueError: If the graph is wider than one thread holds
            (`contract.check_gpu_widths`).

    """

    def __init__(
        self,
        graph: SweepGraph,
        blend_alpha: float = 1.0,
        bw: int = 128,
        max_out: float = SWEEP_LLR_MAX,
        *,
        frozen_thr: float,
        quant: SweepQuant | None = None,
    ) -> None:
        import cupy as cp

        self.cp = cp
        #: the fixed-point format of the sweep; None for float
        self.quant = quant
        self.bw = int(bw)
        self.blend_alpha = float(blend_alpha)
        self.max_out = float(max_out)
        self.frozen_thr = float(frozen_thr)
        self.n_wire = int(np.asarray(graph.round_ptr).size) - 1
        corr = graph.corr
        #: the wires each kernel runs (`wire_kinds`)
        self.chain_ids, self.one_ids = wire_kinds(
            graph.round_ptr,
            graph.member_ptr,
            None if corr is None else corr.atom_ptr,
        )
        #: the per-thread arrays' widths, the graph's maxima (`sweep_widths`)
        self.widths = sweep_widths(
            graph.round_ptr,
            graph.member_ptr,
            graph.member_mech_ptr,
            self.chain_ids,
            self.one_ids,
        )
        check_gpu_widths(
            self.widths.max_rounds,
            max(self.widths.chain_members, self.widths.one_members),
            self.widths.max_dummy,
        )
        self._chain_d = upload(self.chain_ids, cp.int32)
        self._one_d = upload(self.one_ids, cp.int32)
        self._graph_d = tuple(
            upload(getattr(graph, name), getattr(cp, dt))
            for name, dt in GRAPH_ARRAYS.items()
        )

        # blend target `[n_mech]`, indexed by global mechanism: `cond_llr` on the
        # loss mechanisms, zero on the Pauli ones; unread at blend_alpha 1
        n_mech = int(graph.num_mech)
        if self.blend_alpha < 1.0:
            st = np.zeros(n_mech, dtype=np.float32)
            st[int(graph.num_mech_pauli) :] = graph.cond_llr
            self.static_llr = cp.asarray(st)
        else:
            self.static_llr = cp.zeros(1, dtype=cp.float32)  # never dereferenced
        #: n_lanes -> (wire_active_d, found_d)
        self._bufs: dict[int, tuple[Any, Any]] = {}
        #: mechanism name -> its `SweepState`, in composition order
        self._mech: dict[str, SweepState] = {}
        if corr is not None and corr.num_pairs:
            self._mech["patch"] = mechanism("patch").PatchState(corr)
        self._compile()

    def _compile(self) -> None:
        """
        Compile the module for the mechanisms on and take its kernels.
        """
        names = sweep_mechanisms(self._mech)
        self._mech = {n: self._mech[n] for n in names}
        mod = build_module(
            self.widths, names, frozen_thr=self.frozen_thr, quant=self.quant
        )
        chain, one = sweep_kernel_names(names)
        self.k_chain, self.k_one = mod.get_function(chain), mod.get_function(one)
        for state in self._mech.values():
            state.bind(mod)

    @property
    def mechanisms(self) -> tuple[str, ...]:
        """The mechanisms this sweeper's module composes, in order."""
        return tuple(self._mech)

    def enable_soft(self, tables: dict[str, npt.NDArray[Any]]) -> None:
        """
        Compile in the soft merge (`sweep_soft`), before the first batch.

        A captured graph records the kernels it launched, so this cannot
        change a graph already built.

        Args:
            tables: the soft plan's host arrays (`soft_merge.soft_tables`).

        Raises:
            RuntimeError: If a batch already ran.
            ValueError: If `blend_alpha` is not 1 or `max_out` is not below
                the freeze threshold.

        """
        if self._bufs:
            raise RuntimeError(
                "enable_soft after a batch: graphs may hold the old kernels"
            )
        if self.blend_alpha != 1.0:
            raise ValueError("the soft merge needs blend_alpha 1")
        if self.max_out >= self.frozen_thr:
            # softness reads twins' priors that other threads write: safe only
            # while no write reads as frozen
            raise ValueError(
                f"the soft merge needs max_out below FROZEN_THR ({self.frozen_thr}), "
                f"not {self.max_out} (the BP and relay stages pass LADDER_MAX_OUT)"
            )
        self._mech["soft"] = mechanism("soft").SoftState(tables)
        self._compile()

    def ensure_batch(self, n_lanes: int) -> tuple[cp.ndarray, cp.ndarray]:
        """
        Allocate, once per width, the activity buffers the captured graph reads.

        A captured graph records a buffer's address, so `set_active` copies into
        these arrays; rebinding one would leave the graph reading old memory.
        Allocation is here because `emit` runs during capture.

        Args:
            n_lanes: batch width.

        Returns:
            `(wire_active_d, found_d)` on the device: uint8 `[max(n_wire, 1),
            n_lanes]`, and uint8 `[n_lanes]` of zeros, the `found` flags BP
            passes (it freezes no lane).

        """
        cp = self.cp
        buf = self._bufs.get(n_lanes)
        if buf is None:
            buf = (
                cp.zeros((max(self.n_wire, 1), n_lanes), dtype=cp.uint8),
                cp.zeros(n_lanes, dtype=cp.uint8),
            )  # all-zero `found` for BP, which freezes no lane
            self._bufs[n_lanes] = buf
        for state in self._mech.values():
            state.ensure(n_lanes)
        return buf

    def drop_batch(self, n_lanes: int) -> None:
        """
        Free the width-`n_lanes` buffers, once no cached graph reads them.

        Args:
            n_lanes: batch width.

        """
        self._bufs.pop(n_lanes, None)
        for state in self._mech.values():
            state.drop(n_lanes)

    def set_active(self, wire_active: npt.ArrayLike, n_lanes: int) -> None:
        """
        Copy this batch's wire activity into the graph-visible buffer.

        Call before `graph.launch()`, never during capture.

        Args:
            wire_active: bool `[n_wire, n_lanes]`, True where the wire's
                measurement was lost (`loss.masking.loss_masks`).
            n_lanes: batch width.

        Raises:
            ValueError: If `wire_active` is not `[n_wire, n_lanes]`.

        """
        wa = np.ascontiguousarray(wire_active, dtype=np.uint8)
        if wa.shape != (self.n_wire, n_lanes):
            raise ValueError(
                f"wire_active of shape {wa.shape}, not ({self.n_wire}, {n_lanes})"
            )
        wa_d, _ = self.ensure_batch(n_lanes)
        if self.n_wire:
            wa_d[...] = self.cp.asarray(wa)
        for state in self._mech.values():
            state.set_active(wa, n_lanes)

    def permute_patch_state(self, old_B: int, new_B: int, order_d: cp.ndarray) -> None:
        """
        Carry the mechanisms' per-lane state with the lanes through the relay's
        rebatch (a no-op with none that keeps any).

        Args:
            old_B: width the lanes leave.
            new_B: width the lanes move to.
            order_d: int `[new_B]` on the device: lane `i` of the new width is
                lane `order_d[i]` of the old.

        """
        for state in self._mech.values():
            state.permute(old_B, new_B, order_d)

    def plain_args(
        self,
        ids_d: cp.ndarray,
        n_ids: int,
        wa_d: cp.ndarray,
        fnd: cp.ndarray,
        posterior_d: cp.ndarray,
        prior_d: cp.ndarray,
        n_lanes: int,
    ) -> tuple[Any, ...]:
        """
        Return the 21 arguments both plain kernels take: the wire list, then
        `SWEEP_ARGS`. Mechanisms' arguments follow these, in order.

        Args:
            ids_d: int32 on the device, the kernel's wires.
            n_ids: their number.
            wa_d: uint8 `[n_wire, n_lanes]` on the device, the wire activity.
            fnd: uint8 `[n_lanes]` on the device, nonzero on a frozen lane.
            posterior_d: float32 `[n_mech, n_lanes]` on the device.
            prior_d: float32 `[n_mech, n_lanes]` on the device, the prior the
                sweep rewrites.
            n_lanes: batch width.

        Returns:
            The kernel arguments.

        """
        return (
            ids_d,
            np.int32(n_ids),
            *self._graph_d,
            wa_d,
            fnd,
            self.static_llr,
            posterior_d,
            prior_d,
            np.float32(self.blend_alpha),
            np.float32(self.max_out),
            np.int32(n_lanes),
        )

    def emit(
        self,
        prior_d: cp.ndarray,
        posterior_d: cp.ndarray,
        n_lanes: int,
        found_d: cp.ndarray | None = None,
    ) -> None:
        """
        Record the sweep's launches onto the current stream (capture safe).

        Order: the mechanisms' launches before, the chain kernel, the one-round
        kernel, the mechanisms' launches after. The buffers come from
        `ensure_batch(n_lanes)`.

        Args:
            prior_d: float32 `[n_mech, n_lanes]` on the device, the prior the
                sweep rewrites on the active loss mechanisms.
            posterior_d: float32 `[n_mech, n_lanes]` on the device. The sweep
                reads `posterior - prior` as the check evidence; in Relay-BP
                (handed its `prior_in`) this includes the memory term on a
                column with gamma != 0.
            n_lanes: batch width.
            found_d: uint8 `[n_lanes]` on the device, nonzero on a lane the
                relay froze; None (BP) for none.

        """
        wa_d, zero_found = self.ensure_batch(n_lanes)
        # BP has no quorum: the all-zero buffer makes the kernels' lane check a no-op
        fnd = zero_found if found_d is None else found_d
        gy = (n_lanes + self.bw - 1) // self.bw
        mech = self._mech.values()
        for state in mech:
            state.before(n_lanes, gy, self.bw)
        launches = (
            (self.k_chain, self.chain_ids, self._chain_d, "chain_args"),
            (self.k_one, self.one_ids, self._one_d, "one_args"),
        )
        for kernel, ids, ids_d, extra in launches:
            if not ids.size:
                continue
            kernel(
                (int(ids.size), gy),
                (self.bw,),
                self.plain_args(
                    ids_d, int(ids.size), wa_d, fnd, posterior_d, prior_d, n_lanes
                )
                + sum((getattr(state, extra)(n_lanes) for state in mech), ()),
            )
        for state in mech:
            state.after(n_lanes)


__all__ = [
    "GRAPH_ARRAYS",
    "LadderSweepGpu",
    "SweepState",
    "build_module",
    "mechanism",
    "sweep_widths",
    "upload",
    "wire_kinds",
]
