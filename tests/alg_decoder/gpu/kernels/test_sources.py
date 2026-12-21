"""
How the GPU modules are assembled (`gpu/kernels/sources.py`), without a GPU:
the kernels each compiles (NVRTC to PTX), the switches that make BP's and relay
BP's check modules differ, the include expansion, and the sweep's mechanism
names.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from cuda_ptx import entries, ptx

from alg_decoder.gpu.kernels import sources, sweep
from alg_decoder.loss.masking import FROZEN_THR

if TYPE_CHECKING:
    from pathlib import Path


def test_each_module_compiles_the_kernels_its_decoder_launches() -> None:
    assert entries(ptx(sources.BP_BASE)) == {
        "residual_count",
        "zero_buffer_f32",
        "zero_buffer_i32",
        "hard_decision",
    }
    assert entries(ptx(sources.BP_LATCH)) == {"latch_copy", "latch_flag", "latch_merge"}
    bp = sources.bp_source(64, 8, frozen_thr=FROZEN_THR, remove_frozen=False)
    assert entries(ptx(bp)) == {
        "layered_check_compute_inplace",
        "sum_product_check_compute_inplace",
        "layered_var_resync_subset_mw",
        "layered_var_resync_subset_vw",
    }
    assert entries(ptx(sources.RELAY_BASE)) == {
        "residual_count",
        "compute_weight",
        "select_perb_init",
        "select_var_init",
        "select_var_step",
        "select_perb_step",
    }
    assert entries(ptx(sources.RELAY_LATCH)) == {
        "latch_post_copy",
        "latch_flag",
        "latch_restore",
    }
    relay = sources.relay_source(
        64, 8, frozen_thr=FROZEN_THR, var_warps=4, remove_frozen=True
    )
    assert entries(ptx(relay)) == {
        "layered_check_compute_inplace",
        "layered_var_resync_subset",
        "memory_iter_init",
    }


def test_the_decoders_differ_only_by_their_switches() -> None:
    bp = sources.bp_source(64, 8, frozen_thr=FROZEN_THR, remove_frozen=False)
    relay = sources.relay_source(
        64, 8, frozen_thr=FROZEN_THR, var_warps=4, remove_frozen=True
    )
    assert "#define CHECK_OFFSET 1" in bp and "#define CHECK_OFFSET 0" in relay
    assert "#define IDX(i) (i)" in bp
    assert "#define IDX(i) ((long long)(i))" in relay
    assert '#define CHECK_UNROLL _Pragma("unroll 4")' in relay
    assert "#define CHECK_MIN_BLOCKS 2" in bp
    assert f"#define CHECK_MIN_BLOCKS {sources.RELAY_MIN_BLOCKS}" in relay
    # the freeze threshold is the engine's argument, the same for both
    assert (
        "#define BIG_LLR_THR_C 18.0f" in bp and "#define BIG_LLR_THR_C 18.0f" in relay
    )
    # the pin: LLR_MAX, or PIN_INF under exact removal
    assert "#define LLR_MAX_C 20.0f" in bp and "#define LLR_MAX_C 1e+20f" in relay
    # both compile the one min-sum kernel
    ms = sources.load("check_min_sum")
    assert ms in bp and ms in relay


def test_an_include_is_expanded_here_never_by_nvrtc(tmp_path: Path) -> None:
    src = sources.load("sweep")
    assert '#include "' not in src  # cupy's cache would not see the header
    assert "patch_update_one" in src  # patch.h's text is in the source
    assert "excl_messages" in src  # and ladder_rules.h's, the C sweep's rules
    (tmp_path / "a.cuh").write_text('x\n#include "b.h"\ny\n')
    (tmp_path / "b.h").write_text("inner\n")
    assert sources._expand(tmp_path / "a.cuh") == "x\ninner\ny\n"
    (tmp_path / "c.cuh").write_text('#include "missing.h"\n')
    with pytest.raises(FileNotFoundError, match="missing.h"):
        sources._expand(tmp_path / "c.cuh")


def test_mechanisms_compose_in_one_order_once_each() -> None:
    assert sources.sweep_mechanisms(("patch", "soft")) == ("soft", "patch")
    assert sources.sweep_mechanisms(()) == ()
    with pytest.raises(ValueError, match="no sweep mechanism"):
        sources.sweep_mechanisms(("hard",))
    with pytest.raises(ValueError, match="named twice"):
        sources.sweep_mechanisms(("soft", "soft"))
    assert sources.sweep_kernel_names(("patch", "soft")) == (
        "chain_sweep_soft_patched",
        "one_round_sweep_soft_patched",
    )
    # each mechanism's device state is a module of the same name
    for name in sources.SWEEP_MECHANISMS:
        assert sweep.mechanism(name).__name__.endswith(f".sweep_{name}")


def test_the_sweep_sets_its_sections_and_names() -> None:
    widths = sources.SweepWidths(24, 3, 16, 2)
    plain = sources.sweep_source(widths, frozen_thr=FROZEN_THR)
    assert "#define SOFT_THR        18.0f" in plain  # the engine's freeze threshold
    assert "#define SWEEP_SOFT      0" in plain and "#define SWEEP_PATCH     0" in plain
    assert "#define CHAIN_SWEEP     chain_sweep\n" in plain
    assert "#define ONE_ROUND_SWEEP one_round_sweep\n" in plain
    both = sources.sweep_source(widths, ("patch", "soft"), frozen_thr=FROZEN_THR)
    assert "#define SWEEP_SOFT      1" in both and "#define SWEEP_PATCH     1" in both
    assert "#define CHAIN_SWEEP     chain_sweep_soft_patched" in both
    # the soft section packs nothing per lane: a wide one-round wire compiles
    sources.sweep_source(sources.SweepWidths(24, 3, 64, 2), ("soft",), frozen_thr=18.0)
    # every module compiles its kernels (and the patches' own with them)
    assert entries(ptx(plain)) == {"chain_sweep", "one_round_sweep"}
    assert entries(ptx(both)) == {
        "chain_sweep_soft_patched",
        "one_round_sweep_soft_patched",
        "patch_msgs",
        "patch_mark",
    }
