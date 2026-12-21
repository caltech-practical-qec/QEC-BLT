"""
GPU T1's int32 index guard: a batch whose `e * n_lanes + b` would wrap is refused.

The T1 kernels index `c2v` and `posterior` in int32. No GPU needed: the guard
runs before any allocation.
"""

from __future__ import annotations

from typing import cast

import pytest


def test_bp_refuses_a_batch_that_would_wrap_int32() -> None:
    """
    At E = 922,047 edges the wrap is at n_lanes = 2330, reachable through a
    `gpu_bp` stage's `chunk_size`.
    """
    from alg_decoder.gpu.bp import GpuBP

    guard = GpuBP._check_index_range
    limit = GpuBP._INDEX_LIMIT

    class _Fake:
        """
        The two sizes and the limit the guard reads, without a tier.
        """

        _INDEX_LIMIT = limit
        E, n = 922_047, 93_744  # the real knill5 r12 shape

    def fake() -> GpuBP:
        return cast(GpuBP, _Fake())

    guard(fake(), 512)  # the default must stay allowed
    guard(fake(), 2329)  # and everything up to the boundary
    with pytest.raises(ValueError, match="past int32"):
        guard(fake(), 2330)

    # The message must name a usable cap, not just complain.
    with pytest.raises(ValueError, match=r"n_lanes <= 2329"):
        guard(fake(), 100_000)


def test_a_width_s_graph_build_runs_the_guard_before_allocating() -> None:
    """
    `_build_graph` runs the guard before allocating a width's buffers.
    """
    from alg_decoder.gpu.bp import GpuBP

    class _Allocated(Exception):
        """The build reached its first allocation."""

    class _Sweeper:
        def ensure_batch(self, n_lanes: int) -> None:
            raise _Allocated(n_lanes)

    class _Fake:
        """What `_build_graph` reads up to its first allocation, without a tier."""

        _INDEX_LIMIT = GpuBP._INDEX_LIMIT
        _check_index_range = GpuBP._check_index_range
        m, E, n = 1, 922_047, 93_744  # the knill5 r12 mechanism and edge counts
        _sweeper = _Sweeper()

    build = GpuBP._build_graph
    with pytest.raises(_Allocated):
        build(cast(GpuBP, _Fake()), 2329)
    with pytest.raises(ValueError, match="past int32"):
        build(cast(GpuBP, _Fake()), 2330)


def test_the_overflow_knob_is_actually_tunable() -> None:
    """
    A `gpu_bp` stage's `chunk_size` is a config field, so a config can reach the wrap.
    """
    from dataclasses import fields

    from alg_decoder.stages.registry import KINDS

    assert "chunk_size" in {f.name for f in fields(KINDS["gpu_bp"].execution_type)}
