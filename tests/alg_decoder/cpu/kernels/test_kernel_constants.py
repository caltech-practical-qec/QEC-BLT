"""
Constants the C and CUDA kernels and their Python guards must share; a drift
fails silently (over MAX_DEG the CPU kernels zero every decode, past
MAX_ANC_ATOMS the patched sweep overruns, a different clip makes the CPU and GPU
ladders differ).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

_C = Path(__file__).resolve().parents[4] / "src/alg_decoder/cpu/kernels"


def _define(file: str, name: str) -> float:
    m = re.search(rf"#define\s+{name}\s+([0-9.e+-]+)f?\b", (_C / file).read_text())
    assert m, f"{name} not defined in {file}"
    return float(m.group(1))


#: Both CPU ladder sweeps (plain and correlation-patched) and the CUDA sweep
#: take their constants from this header.
_SWEEPS = ("ladder_rules.h",)


def test_both_sweeps_compile_the_one_header() -> None:
    for f in ("ladder_sweep.c", "ladder_sweep_patched.c"):
        src = (_C / f).read_text()
        assert '#include "ladder_sweep_common.h"' in src, f
        assert "#define N_SUB" not in src, f


def test_the_check_degree_guard_is_the_kernels() -> None:
    from alg_decoder.contract import MAX_CHECK_DEG

    assert _define("checkserial_bp.c", "MAX_DEG") == MAX_CHECK_DEG


def test_the_atom_bound_is_the_patched_kernels() -> None:
    """
    `loss.correlation` refuses a one-round wire of more than MAX_ANC_ATOMS
    locations a pair ends on: the patched sweep keeps one per atom.
    """
    from alg_decoder.loss.correlation import MAX_ANC_ATOMS

    assert _define("patch.h", "MAX_ANC_ATOMS") == MAX_ANC_ATOMS


def test_the_ladder_extrinsic_is_clipped_as_on_the_gpu() -> None:
    """
    The CPU driver hands the sweep `clip(llr - prior)` at the sweep's own
    LLR_MAX, as the GPU sweep does.
    """
    from alg_decoder.gpu.kernels.sources import SWEEP_LLR_MAX as LLR_MAX

    assert _define("checkserial_bp.c", "LADDER_LLR_MAX") == LLR_MAX
    for f in _SWEEPS:
        assert _define(f, "LLR_MAX") == LLR_MAX, f
    src = (_C / "checkserial_bp.c").read_text()
    assert "lam_chk[j] = clip_ladder(llr[j] - lad->prior[j])" in src


def test_the_frozen_pin_is_one_value_above_the_sum_product_cut() -> None:
    from alg_decoder.gpu import bp, relay
    from alg_decoder.gpu.kernels import sources
    from alg_decoder.loss.masking import FROZEN_THR

    assert bp.PIN_INF == relay.PIN_INF and bp.PIN_INF > 1e19
    # BP's sum-product treats a message above 1e19 as the pin (check_sum_product.cuh)
    src = sources.bp_source(8, 3, frozen_thr=FROZEN_THR, remove_frozen=True)
    assert "void sum_product_check_compute_inplace(" in src and "av > 1e19f" in src
    assert np.float32(bp.PIN_INF) == np.float32(1e20)
