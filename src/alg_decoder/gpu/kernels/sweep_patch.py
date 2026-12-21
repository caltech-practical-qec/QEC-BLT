"""
Correlation patches, a mechanism of the GPU ladder sweep, and their per-lane
state.

`sweep.LadderSweepGpu` composes them when its factor graph carries correlated
pairs (the graph's `corr`). The patch code is the kernels' compile-time
`SWEEP_PATCH` section (`cuda/sweep.cuh`), not a runtime branch, so the
unpatched kernels keep their exact floats. Its arithmetic is the C kernel's
`patch.h` compiled as device functions, so CPU and GPU patches share one text.
Per-shot state is `active` `[n_pair, n_lanes]` and `msg`, `ext`
`[6 n_pair, n_lanes]`. A pair is active on a shot when both its wires are lost.

Schedule: flooding, as on the CPU. Before each sweep `patch_msgs` turns the
previous sweep's extrinsics into this sweep's messages; after it `patch_mark`
sets the device word `have_ext`. `set_active` resets the state once per decode
(a BP call, a relay chunk), so a captured graph needs no per-replay arguments.
In the relay the patch messages persist across a chunk's legs, whereas the CPU
kernel resets them at each leg's cold start.

With the soft merge both sections compile in, the soft arguments before the
patch ones; they interact only through the data.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import numpy.typing as npt

from alg_decoder.gpu.kernels.sweep import SweepState, upload

if TYPE_CHECKING:
    import cupy as cp

    class PatchPlan(Protocol):
        """
        What `PatchState` reads of a `loss.correlation.Correlation`.

        A protocol, because this package may not import `loss`.
        """

        @property
        def num_pairs(self) -> int:
            """Number of pairs, `n_pair`."""

        @property
        def logF(self) -> npt.NDArray[np.float32]:
            """float32 `[n_pair, 3, 3]` each pair's log factor."""

        @property
        def wire(self) -> npt.NDArray[np.int32]:
            """int32 `[n_pair, 2]` each end's wire."""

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


#: One width's per-lane state on the device: `(active, msg, ext, have_ext)`.
PatchBuffers = tuple[Any, Any, Any, Any]


class PatchState(SweepState):
    """
    The pairs' device tables, their per-batch state, and the launches.

    Buffers are allocated per width outside capture, written into (never
    rebound) before a launch, and read by address inside captured graphs.

    Args:
        plan: the factor graph's correlated pairs.

    """

    def __init__(self, plan: PatchPlan) -> None:
        import cupy as cp

        self.cp = cp
        self.num_patches = int(plan.num_pairs)
        #: int64 `[n_pair, 2]` each end's wire: a pair is active where both are lost
        self.wire = np.asarray(plan.wire, dtype=np.int64).reshape(-1, 2)
        csr = plan.kernel_csr()
        self.logF = upload(plan.logF, cp.float32)
        self.lad_ep = tuple(
            upload(csr[k], cp.int32) for k in ("lad_ep_ptr", "lad_ep_id", "lad_ep_rung")
        )
        self.atoms = (
            upload(plan.atom_ptr, cp.int32),
            upload(plan.atom_share, cp.float32),
            upload(plan.atom_member, cp.int32),
            upload(plan.atom_q, cp.float32),
        )
        self.anc_ep = tuple(
            upload(csr[k], cp.int32) for k in ("anc_ep_ptr", "anc_ep_id", "anc_ep_atom")
        )
        #: n_lanes -> (active, msg, ext, have_ext)
        self._bufs: dict[int, PatchBuffers] = {}

    def bind(self, mod: Any) -> None:
        """
        Take `patch_msgs` and `patch_mark` from the sweeper's module.

        Args:
            mod: the sweeper's `cupy.RawModule`.

        """
        self.k_msgs = mod.get_function("patch_msgs")
        self.k_mark = mod.get_function("patch_mark")

    def ensure(self, n_lanes: int) -> PatchBuffers:
        """
        Allocate width `n_lanes`'s state on first use; outside capture.

        Args:
            n_lanes: batch width.

        Returns:
            `(active, msg, ext, have_ext)` on the device: uint8 `[n_patch,
            n_lanes]`, float32 `[6 * n_patch, n_lanes]` twice, and the int32
            word `[1]`; `n_patch` at least 1.

        """
        cp = self.cp
        buf = self._bufs.get(n_lanes)
        if buf is None:
            n = max(self.num_patches, 1)
            buf = (
                cp.zeros((n, n_lanes), dtype=cp.uint8),
                cp.zeros((6 * n, n_lanes), dtype=cp.float32),
                cp.zeros((6 * n, n_lanes), dtype=cp.float32),
                cp.zeros(1, dtype=cp.int32),
            )
            self._bufs[n_lanes] = buf
        return buf

    def drop(self, n_lanes: int) -> None:
        """
        Free width `n_lanes`'s state.

        Args:
            n_lanes: batch width.

        """
        self._bufs.pop(n_lanes, None)

    def active(self, wire_active: npt.ArrayLike) -> npt.NDArray[np.bool_]:
        """
        Find the active pairs: both wires lost.

        Args:
            wire_active: bool `[n_wire, n_lanes]`.

        Returns:
            bool `[n_pair, n_lanes]`.

        """
        wa = np.asarray(wire_active, dtype=bool)
        return np.asarray(wa[self.wire[:, 0]] & wa[self.wire[:, 1]])

    def set_active(self, wire_active: npt.NDArray[np.uint8], n_lanes: int) -> None:
        """
        Set the batch's pair activity and reset messages to neutral.

        Args:
            wire_active: uint8 `[n_wire, n_lanes]`, nonzero where a wire is
                lost.
            n_lanes: batch width.

        """
        act, msg, ext, have = self.ensure(n_lanes)
        if self.num_patches:
            a = self.active(wire_active)
            act[...] = self.cp.asarray(np.ascontiguousarray(a, dtype=np.uint8))
        msg.fill(0)
        ext.fill(0)
        have.fill(0)

    def permute(self, old_B: int, new_B: int, order_d: cp.ndarray) -> None:
        """
        Carry the per-lane state through a relay rebatch.

        Args:
            old_B: width the lanes leave.
            new_B: width the lanes move to.
            order_d: int `[new_B]` on the device: lane `i` of the new width is
                lane `order_d[i]` of the old.

        """
        oa, om, oe, oh = self.ensure(old_B)
        na, nm, ne, nh = self.ensure(new_B)
        na[...] = oa[:, order_d]
        nm[...] = om[:, order_d]
        ne[...] = oe[:, order_d]
        nh[...] = oh

    def chain_args(self, n_lanes: int) -> tuple[Any, ...]:
        """
        Return the pairs' chain tables and width `n_lanes`'s state.

        Args:
            n_lanes: batch width.

        Returns:
            The kernel arguments.

        """
        act, msg, ext, _ = self.ensure(n_lanes)
        return (self.logF, act, *self.lad_ep, msg, ext)

    def one_args(self, n_lanes: int) -> tuple[Any, ...]:
        """
        Return the pairs' atom tables and width `n_lanes`'s state.

        Args:
            n_lanes: batch width.

        Returns:
            The kernel arguments.

        """
        act, msg, ext, _ = self.ensure(n_lanes)
        return (self.logF, act, *self.atoms, *self.anc_ep, msg, ext)

    def before(self, n_lanes: int, gy: int, bw: int) -> None:
        """
        Record `patch_msgs`: this sweep's messages from the last extrinsics.

        Args:
            n_lanes: batch width.
            gy: the sweep's grid height.
            bw: the sweep's block width.

        """
        act, msg, ext, have = self.ensure(n_lanes)
        if self.num_patches:
            self.k_msgs(
                (self.num_patches, gy),
                (bw,),
                (
                    self.logF,
                    act,
                    msg,
                    ext,
                    have,
                    np.int32(self.num_patches),
                    np.int32(n_lanes),
                ),
            )

    def after(self, n_lanes: int) -> None:
        """
        Record `patch_mark`: extrinsics exist from now on.

        Args:
            n_lanes: batch width.

        """
        self.k_mark((1,), (1,), (self.ensure(n_lanes)[3],))


__all__ = ["PatchState"]
