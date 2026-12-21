"""
The linear model: the ladder model's graph and static priors, with no
ladder and no correlated factors, each pair merged into its slots' hazards
the way the `_indep` circuit merges it.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest
import stim
from small_loss_circuits import steane_memory

from alg_decoder.dem_tools import build_map, store
from alg_decoder.dem_tools.circuit_to_map.circuit import pair_sites, read
from alg_decoder.dem_tools.map_to_context.linear import pair_slots, q_star

if TYPE_CHECKING:
    from pathlib import Path

    from alg_decoder.dem_tools.circuit_to_map.dem_map import DemMap


# What the two models share: the graph, the masking and the location model.
SHARED = (
    "num_mech_pauli num_mech num_measurements num_detectors num_observables "
    "pauli_p pauli_llr mech_meas mech_kind loc_meas loc_mech_start loc_mech_end "
    "mech_of_edge edge_probs"
).split()
# What the linear model leaves empty.
LADDER_AND_PAIRS = (
    "wire_meas round_lo round_hi wire_pre_prior round_prior round_P "
    "cell_prior round_p_empty common_round common_mech common_p member_locs "
    "member_mechs member_p member_mech_p all_mech all_meas all_p corr_loc "
    "corr_wire corr_p3 corr_logF corr_frac corr_logF_cell"
).split()


def _indep(circuit: stim.Circuit) -> stim.Circuit:
    """
    Rewrite each `I_ERROR(p)` followed by `II_ERROR(p3)` as `I_ERROR(q*)`.

    Written independently of `linear.independent_p_I`.
    """
    flat = list(circuit.flattened())
    out, i = stim.Circuit(), 0
    while i < len(flat):
        ins = flat[i]
        nxt = flat[i + 1] if i + 1 < len(flat) else None
        if ins.name == "I_ERROR" and nxt is not None and nxt.name == "II_ERROR":
            assert ins.targets_copy() == nxt.targets_copy()
            q = q_star(ins.gate_args_copy()[0], nxt.gate_args_copy()[0])
            out.append("I_ERROR", ins.targets_copy(), q)
            i += 2
            continue
        out.append(ins)
        i += 1
    return out


def _same(a: Any, b: Any) -> bool:
    if hasattr(a, "tocsr"):
        return cast(bool, a.shape == b.shape and (a != b).nnz == 0)
    return np.array_equal(np.asarray(a), np.asarray(b))


def test_q_star_matches_the_chance_neither_atom_is_lost() -> None:
    p, p3 = 5e-4, 5e-4
    q = q_star(p, p3)
    assert q == pytest.approx(7.499e-4, abs=1e-7)  # independent_loss's figure
    assert (1 - q) ** 2 == pytest.approx((1 - p) ** 2 * (1 - p3), rel=1e-15)
    assert q_star(p, 0.0) == p


def test_each_pair_merges_into_its_own_slots(
    steane_corr: stim.Circuit, steane_map: DemMap
) -> None:
    """
    The slot `pair_slots` picks for each atom is that atom's `I_ERROR`
    right before the `II_ERROR` (`circuit.pair_sites`), commuted or not.
    """
    locs = steane_map.locations
    slots = pair_slots(locs, steane_map.corr_loc)
    sites = pair_sites(read(steane_corr))
    assert len(sites) == len(slots) > 0
    for (a, b, layer, _), (sa, sb) in zip(sites, slots):
        assert (locs.target_qubit[sa], locs.target_layer[sa]) == (a, layer)
        assert (locs.target_qubit[sb], locs.target_layer[sb]) == (b, layer)


def test_the_linear_context_is_the_graph_without_the_ladder(steane_map: DemMap) -> None:
    ladder, lin = steane_map.context(), steane_map.context(model="linear")
    assert (ladder.model, lin.model) == ("ladder", "linear")
    for k in SHARED:
        assert _same(getattr(lin, k), getattr(ladder, k)), k
    assert _same(lin.H_csr, ladder.H_csr) and _same(lin.L_csr, ladder.L_csr)
    for k in LADDER_AND_PAIRS:
        assert len(getattr(lin, k)) == 0, k
    for k in (
        "round_ptr",
        "cell_ptr",
        "member_ptr",
        "member_loc_ptr",
        "member_mech_ptr",
    ):
        assert _same(getattr(lin, k), [0]), k  # a CSR pointer over nothing
    assert (lin.loc_slot == -1).all() and lin.memory_structured
    # the pairs' loss is in the hazards: more loss than the ladder's p_I alone
    assert lin.loc_hazard.sum() > ladder.loc_hazard.sum()


def test_without_correlated_loss_the_static_priors_are_the_ladders() -> None:
    m = build_map(steane_memory(rounds=3), n_workers=1)
    ladder, lin = m.context(), m.context(model="linear")
    for k in ("cond_llr", "loc_hazard", "loc_prior", "loc_share"):
        assert _same(getattr(lin, k), getattr(ladder, k)), k


@pytest.mark.parametrize("commute", [False, True])
def test_correlated_loss_merges_like_the_indep_circuit(
    steane_corr: stim.Circuit, commute: bool
) -> None:
    """
    The correlated circuit's linear context is the `_indep` circuit's.

    Commuted, the `_indep` circuit lacks the `II_ERROR` barriers and merges
    further, so the static priors agree only to float rounding.
    """
    lin = build_map(steane_corr, commute=commute, n_workers=1).context(model="linear")
    ind_map = build_map(_indep(steane_corr), commute=commute, n_workers=1)
    ind = ind_map.context(model="linear")
    assert _same(lin.H_csr, ind.H_csr) and _same(lin.L_csr, ind.L_csr)
    assert _same(lin.mech_meas, ind.mech_meas) and _same(lin.pauli_p, ind.pauli_p)
    if not commute:
        for f in dataclasses.fields(lin):
            assert _same(getattr(lin, f.name), getattr(ind, f.name)), f.name
    else:
        np.testing.assert_allclose(lin.cond_llr, ind.cond_llr, rtol=1e-5)


def test_a_context_must_be_what_its_model_says(steane_map: DemMap) -> None:
    ladder, lin = steane_map.context(), steane_map.context(model="linear")
    with pytest.raises(ValueError, match="linear context has no ladder"):
        dataclasses.replace(ladder, model="linear")
    with pytest.raises(ValueError, match="its ladder is missing"):
        dataclasses.replace(lin, model="ladder")
    with pytest.raises(ValueError, match="model 'other'"):
        steane_map.context(model="other")


def test_the_linear_context_is_stored_with_no_ladder_and_no_pairs(
    steane_map: DemMap, tmp_path: Path
) -> None:
    circuit = steane_memory(rounds=3, p3=5e-4)
    lin = steane_map.context(circuit, model="linear")
    store.save_context(tmp_path / "c.npz", lin, circuit)
    back = store.load_dem_context(tmp_path / "c.npz")
    assert back.model == "linear"
    assert all(
        _same(getattr(lin, f.name), getattr(back, f.name))
        for f in dataclasses.fields(lin)
    )

    # every loss mechanism a plain variable: no wire, no all-round mechanism,
    # no correlated pair
    assert len(lin.wire_meas) == len(lin.all_mech) == len(lin.corr_loc) == 0
    assert lin.num_mech_loss and len(lin.cond_llr) == lin.num_mech_loss


def test_a_file_from_before_the_model_field_loads_as_ladder(
    steane_map: DemMap, tmp_path: Path
) -> None:
    c = steane_map.context()
    store.save_context(tmp_path / "c.npz", c, steane_memory(rounds=3, p3=5e-4))
    with np.load(tmp_path / "c.npz") as z:
        d = {k: z[k] for k in z.files if k != "ctx_model"}
    d["format"] = np.array("dem_context/3")
    np.savez(tmp_path / "old.npz", **d)
    assert store.load_dem_context(tmp_path / "old.npz").model == "ladder"
