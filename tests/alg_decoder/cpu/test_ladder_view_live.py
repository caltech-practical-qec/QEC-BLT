"""
The CPU stack's per-shot ladder view infers the wires the shot lost, no others.

`views.ladder_view` keeps the chains and the one-round wires with members whose
loss mechanisms are unfrozen; that set must equal masking's `wire_active`, as on
the GPU tiers. The DEM pipeline gives every chain a common mechanism, so the test
removes the commons of every third chain to cover chains without one.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

#: the gross r12 one-bit memory's noise without and with pair loss
#: (`loss_two_corr` 0 and 0.5; `decode_contexts.memory_dem`)
NOISES: dict[str, dict[str, float]] = {
    "c0": {"p_loss_single": 1e-3, "loss_two_corr": 0.0},
    "c0.5": {},
}


@pytest.mark.parametrize("noise", list(NOISES))
def test_the_view_keeps_exactly_the_lost_wires(noise: str) -> None:
    from decode_contexts import memory_dem

    from alg_decoder.cpu.views import ladder_view, pack_ladder
    from alg_decoder.loss.graph import factor_graph
    from alg_decoder.loss.masking import loss_masks

    g = factor_graph(memory_dem(12, **NOISES[noise]))
    chains = g.chain_wires
    # every third chain loses the commons of all its rounds
    n_round = len(g.round_P)
    wire_of_round = np.repeat(np.arange(g.num_wires), np.diff(g.round_ptr))
    common_round = np.repeat(np.arange(n_round), np.diff(g.common_ptr))
    keep = ~np.isin(wire_of_round[common_round], chains[::3])
    common_ptr = np.zeros(n_round + 1, dtype=np.int32)
    np.cumsum(np.bincount(common_round[keep], minlength=n_round), out=common_ptr[1:])
    g = dataclasses.replace(
        g,
        common_ptr=common_ptr,
        common_mech=g.common_mech[keep],
        common_p=g.common_p[keep],
    )
    has_common = np.zeros(g.num_wires, dtype=bool)
    has_common[wire_of_round[common_round[keep]]] = True
    no_common = ~has_common[chains]
    assert no_common.any(), "the case this pins is absent from this DEM"
    lc, H = pack_ladder(g), g.H_csr.tocsc()
    rng = np.random.default_rng(0)
    meas_lost = rng.random((6, g.num_measurements)) < 0.05
    llr, wa = loss_masks(g, meas_lost, blend_alpha=1.0)
    seen_commonless = 0
    groups = g.group_wires
    chain_a, group_a = wa[chains], wa[groups]
    for b in range(meas_lost.shape[0]):
        v = ladder_view(H, lc, np.asarray(llr[b], np.float32))
        chain_live = np.flatnonzero(np.isin(chains, v["wire_live"]))
        group_live = np.flatnonzero(np.isin(groups, v["wire_live"]))
        assert np.array_equal(chain_live, np.flatnonzero(chain_a[:, b]))
        assert np.array_equal(group_live, np.flatnonzero(group_a[:, b]))
        seen_commonless += int(no_common[chain_live].sum())
    assert seen_commonless > 0, "no common-less chain was lost: vacuous"
