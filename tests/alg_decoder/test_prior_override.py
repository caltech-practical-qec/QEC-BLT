"""
The per-shot prior hook (`loss.masking.override_priors`,
`decoder.Decoder.decode(channel_llr=)`).

Off by default; handing it the masking's own priors decodes bit-identically;
it reaches the stages; and it can never reopen a mechanism the loss masking
froze. On the r04 DEM with a CPU-only cascade, so no GPU is needed.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pytest

from alg_decoder.decoder import Decoder
from alg_decoder.loss.masking import BIG_LLR, FROZEN_THR, loss_masks

if TYPE_CHECKING:
    from alg_decoder.decoder import CascadeResult
    from alg_decoder.dem_tools.context import DemContext
    from alg_decoder.loss.graph import FactorGraph

CASCADE = [
    {
        "kind": "cpu_sweep",
        "name": "p0",
        "knobs": {"loss_mode": "mask", "threads": 2},
    }
]


def _ctx() -> DemContext:
    from decode_contexts import r04_dem

    return r04_dem()


@functools.lru_cache(maxsize=1)
def _graph() -> FactorGraph:
    """The r04 DEM's factor graph: what the decoder masks."""
    from alg_decoder.loss.graph import factor_graph

    return factor_graph(_ctx())


def _shots(
    n_shots: int = 12, seed: int = 5, n_lost: int = 3, n_err: int = 4
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.bool_]]:
    """
    Detector values of a few random Pauli mechanisms, with lost chain wire
    measurements.
    """
    ctx = _graph()
    rng = np.random.default_rng(seed)
    meas_lost = np.zeros((n_shots, ctx.num_measurements), dtype=bool)
    lad_meas = np.unique(ctx.wire_meas[ctx.chain_wires])
    H = ctx.H_csr.tocsc()
    det = np.zeros((n_shots, ctx.H_csr.shape[0]), dtype=np.uint8)
    for b in range(n_shots):
        meas_lost[b, rng.choice(lad_meas, size=n_lost, replace=False)] = True
        cols = rng.choice(ctx.num_mech_pauli, size=n_err, replace=False)
        det[b] = np.asarray(H[:, cols].sum(axis=1)).ravel() % 2
    return det, meas_lost


def _decoder() -> Decoder:
    from legacy_specs import config_of

    return Decoder(config_of(CASCADE, blend_alpha=0.0), _ctx())


def _run(
    dec: Decoder,
    det: npt.NDArray[np.uint8],
    meas_lost: npt.NDArray[np.bool_],
    **kw: Any,
) -> CascadeResult:
    """Decode keeping every shot's correction (`Decoder.decode`)."""
    return dec.decode(det, meas_lost, project=False, **kw).result


def test_masking_priors_decode_bit_identically() -> None:
    det, meas_lost = _shots()
    dec = _decoder()
    masked, _wa = loss_masks(_graph(), meas_lost, blend_alpha=0.0)
    plain = _run(dec, det, meas_lost)
    hooked = _run(dec, det, meas_lost, channel_llr=masked.copy())
    np.testing.assert_array_equal(plain.corrections, hooked.corrections)
    np.testing.assert_array_equal(plain.accept_tier, hooked.accept_tier)


def test_the_override_reaches_the_stage() -> None:
    """Freezing the mechanisms a shot's plain decode used changes its correction."""
    det, meas_lost = _shots()
    dec = _decoder()
    masked, _wa = loss_masks(_graph(), meas_lost, blend_alpha=0.0)
    plain = _run(dec, det, meas_lost)
    llr = masked.copy()
    used = plain.corrections.astype(bool)
    used[:, _ctx().num_mech_pauli :] = False  # Pauli mechanisms only
    assert used.any()
    llr[used] = BIG_LLR
    hooked = _run(dec, det, meas_lost, channel_llr=llr)
    moved = (hooked.corrections.astype(bool) & used).any(axis=1)
    assert not moved.any()  # a frozen mechanism is never in a correction


def test_reopening_a_frozen_column_raises() -> None:
    det, meas_lost = _shots()
    masked, _wa = loss_masks(_graph(), meas_lost, blend_alpha=0.0)
    llr = masked.copy()
    b, c = np.argwhere(masked >= FROZEN_THR)[0]
    llr[b, c] = 3.0
    with pytest.raises(ValueError, match="reopen"):
        _run(_decoder(), det, meas_lost, channel_llr=llr)


@pytest.mark.parametrize("bad", ["shape", "nan"])
def test_malformed_priors_raise(bad: str) -> None:
    det, meas_lost = _shots()
    masked, _wa = loss_masks(_graph(), meas_lost, blend_alpha=0.0)
    llr = masked[:, :-1] if bad == "shape" else masked.copy()
    if bad == "nan":
        llr[0, 0] = np.nan
    with pytest.raises(ValueError):
        _run(_decoder(), det, meas_lost, channel_llr=llr)
