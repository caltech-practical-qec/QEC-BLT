"""
The GPU sweep's per-thread arrays are compiled to the factor graph's own widths,
and a graph past `contract.check_gpu_widths`'s ceilings is refused before
anything compiles. No device: cupy is replaced by a stand-in.
"""

from __future__ import annotations

import sys
from typing import Any
from unittest import mock

import numpy as np
import pytest
from ladder_dems import Round, general_dem, plain

from alg_decoder.contract import GPU_MAX_DUMMY, GPU_MAX_MEMBERS, GPU_MAX_ROUNDS
from alg_decoder.gpu.kernels.sources import SweepWidths, sweep_source
from alg_decoder.loss.graph import factor_graph
from alg_decoder.loss.masking import FROZEN_THR


def test_the_source_defines_the_requested_widths() -> None:
    src = sweep_source(SweepWidths(12, 3, 5, 2), frozen_thr=FROZEN_THR)
    for line in (
        "#define MAX_ROUNDS      12\n",
        "#define CHAIN_MEMBERS   3\n",
        "#define ONE_MEMBERS     5\n",
        "#define MAX_DUMMY       2\n",
    ):
        assert line in src
    # a C array needs an entry, a chain two rounds
    with pytest.raises(ValueError, match="2 rounds and 1 entry"):
        sweep_source(SweepWidths(1, 3, 5, 2), frozen_thr=FROZEN_THR)
    with pytest.raises(ValueError, match="2 rounds and 1 entry"):
        sweep_source(SweepWidths(4, 3, 0, 2), frozen_thr=FROZEN_THR)


def _graph() -> Any:
    """
    Wires 0 and 2 chains (3 and 2 rounds), 1 and 4 one-round wires with
    members, 3 a one-round wire with none.
    """
    four = [plain(0.1, name) for name in "ghij"]
    wires = [
        [
            Round(0.4, [plain(0.2, "a"), plain(0.3, "b")]),
            Round(0.3, [(0.5, [("c", 0.5), ("d", 0.5), ("e", 0.2)])], [("f", 0.5)]),
            Round(0.3),
        ],
        [Round(1.0, four)],
        [Round(0.5, [plain(0.4, "k")]), Round(0.5)],
        [Round(1.0)],
        [Round(1.0, [plain(0.3, "m")])],
    ]
    return factor_graph(general_dem(wires))


def test_the_kernels_wire_lists_are_read_off_round_ptr() -> None:
    from alg_decoder.gpu.kernels.sweep import sweep_widths, wire_kinds

    g = _graph()
    chain, one = wire_kinds(g.round_ptr, g.member_ptr)
    assert chain.tolist() == [0, 2] and one.tolist() == [1, 4]
    # a memberless one-round wire runs when a pair reads its location variable
    atom_ptr = np.array([0, 0, 0, 0, 2, 2])
    assert wire_kinds(g.round_ptr, g.member_ptr, atom_ptr)[1].tolist() == [1, 3, 4]
    widths = sweep_widths(g.round_ptr, g.member_ptr, g.member_mech_ptr, chain, one)
    assert widths == SweepWidths(
        max_rounds=3, chain_members=2, one_members=4, max_dummy=3
    )


def _too_wide() -> list[tuple[str, int, list[list[Round]]]]:
    """One graph past each ceiling: (the refusal's words, the ceiling, wires)."""
    rounds = [Round(0.1)] * (GPU_MAX_ROUNDS + 1)
    members = [plain(0.001, f"x{i}") for i in range(GPU_MAX_MEMBERS + 1)]
    dummy = (0.5, [(f"y{i}", 0.5) for i in range(GPU_MAX_DUMMY + 1)])
    return [
        ("rounds of one wire", GPU_MAX_ROUNDS, [rounds]),
        ("members of one round", GPU_MAX_MEMBERS, [[Round(1.0, members)]]),
        ("mechanisms of one member", GPU_MAX_DUMMY, [[Round(1.0, [dummy])]]),
    ]


def test_the_sweeper_compiles_the_graphs_widths_and_refuses_past_the_ceilings() -> None:
    import alg_decoder.gpu.kernels.sweep as sweep

    seen: list[SweepWidths] = []

    def fake_build(widths: SweepWidths, *_: Any, **__: Any) -> mock.MagicMock:
        seen.append(widths)
        return mock.MagicMock()

    with (
        mock.patch.dict(sys.modules, {"cupy": mock.MagicMock()}),
        mock.patch.object(sweep, "build_module", fake_build),
    ):
        sw = sweep.LadderSweepGpu(_graph(), frozen_thr=FROZEN_THR)
        assert seen == [SweepWidths(3, 2, 4, 3)]
        assert sw.chain_ids.tolist() == [0, 2] and sw.one_ids.tolist() == [1, 4]
        for name, ceiling, wires in _too_wide():
            wide = factor_graph(general_dem(wires))
            with pytest.raises(ValueError, match=f"{ceiling + 1} {name}"):
                sweep.LadderSweepGpu(wide, frozen_thr=FROZEN_THR)
    assert len(seen) == 1  # nothing compiled for a refused graph


def test_a_decoder_with_a_gpu_stage_refuses_a_wide_graph_when_it_loads() -> None:
    """Checked when the DEM is loaded, before any stage is built."""
    from alg_decoder import config
    from alg_decoder.decoder import Decoder, has_gpu

    cfg = config.named("loss_reliable_first_2026_11")
    assert has_gpu(cfg)
    for name, _ceiling, wires in _too_wide():
        with pytest.raises(ValueError, match=name):
            Decoder(cfg, general_dem(wires))
