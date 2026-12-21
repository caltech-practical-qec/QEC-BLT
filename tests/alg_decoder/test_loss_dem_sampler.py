"""
The loss DEM against QEC-Atom's sampler: the loss physics every decoder
shares.

`cross_check_stim` reuses the DEM tools' splicer
(`dem_tools.circuit_to_map.splice`), so it cannot see an error in it; here
QEC-Atom's `TableauSampler` is the reference for `problem.circuit_dem`:

- A forced loss (one `I_ERROR` slot at p = 1 in a noiseless copy of the
  circuit): every sampled (detectors, observables) is its location's
  baseline shift plus a combination of its gauge mechanisms, and the samples
  span every one of those directions but an erased readout's coin, which the
  data never take.
- The noisy circuit: each measurement is lost at
  `1 - prod(1 - hazard) * prod(1 - p3)` over its locations and the pairs
  that end on them.

Every slot on the lossy Steane memory; sampled slots on the gross
[[144,12,12]] memories the paper decodes (slow).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
import numpy.typing as npt
import pytest
import stim
from problems import full_shot_context, noise

if TYPE_CHECKING:
    from alg_decoder.dem_tools.context import DemContext

#: The family's loss rates (`problems.NOISE_FIELDS`) raised tenfold for the
#: rate test on the small memory, so that each shot loses a few measurements
HIGH_LOSS = {"p_loss_single": 5e-3, "p_loss_two": 1e-2, "p_loss_idle": 1e-3}
#: Bound on a count's distance from its expectation, in standard deviations
Z_MAX = 5.5


def _steane(basis: Literal["X", "Z"], **rates: float) -> stim.Circuit:
    """QEC-Atom's lossy Steane memory, 4 rounds, one-bit teleportation every 2."""
    params = noise(**rates)
    return full_shot_context(
        "steane", rounds=4, basis=basis, period=2, noise_params=params
    ).circuit


def _gross(basis: Literal["X", "Z"]) -> stim.Circuit:
    """The gross [[144,12,12]] 12-round memory, one-bit teleportation every 4."""
    return full_shot_context("gross_144_12_12", rounds=12, basis=basis).circuit


def one_loss_circuit(circuit: stim.Circuit, slot: int) -> stim.Circuit:
    """
    Copy a circuit without its noise, but for one loss slot made certain.

    Args:
        circuit: The noisy circuit.
        slot: The `I_ERROR` target, counted over the flattened circuit (the
            DEM map's slots, `Locations.target_loc`).

    Returns:
        The circuit with that atom lost there for sure and no other noise
        (no Pauli channel, no measurement flip, no other loss).

    """
    out, t = stim.Circuit(), 0
    for ins in circuit.flattened():
        gate = stim.gate_data(ins.name)
        if ins.name == "I_ERROR":
            for target in ins.targets_copy():
                if t == slot:
                    out.append("I_ERROR", [target], [1.0])
                t += 1
        elif gate.produces_measurements:
            out.append(ins.name, ins.targets_copy())
        elif not gate.is_noisy_gate:
            out.append(ins)
    return out


def _reduce(table: dict[int, int], v: int) -> int:
    """`v` less its part in the span of an echelon table: 0 iff in it."""
    while v and v.bit_length() - 1 in table:
        v ^= table[v.bit_length() - 1]
    return v


def _add(table: dict[int, int], v: int) -> None:
    """Extend an echelon table (leading bit -> row) by `v`."""
    if v := _reduce(table, v):
        table[v.bit_length() - 1] = v


def _mask(bits: npt.ArrayLike) -> int:
    """Bit indices as one bit mask."""
    v = 0
    for b in np.asarray(bits, np.int64):
        v |= 1 << int(b)
    return v


def _bits(dets: npt.NDArray[np.bool_], obs: npt.NDArray[np.bool_]) -> int:
    """(detectors, observables) as one bit mask, the observables after."""
    return _mask(np.flatnonzero(np.concatenate([dets, obs])))


def _location_dem(dem: DemContext, li: int) -> tuple[int, dict[int, int]]:
    """
    A location's loss DEM in the context: `(shift, gauge)`, the XOR of its
    p = 1 mechanisms and the echelon table of its p = 1/2 ones.
    """
    n_P, n_det = dem.num_mech_pauli, dem.num_detectors
    H, L = dem.H_csr.tocsc(), dem.L_csr.tocsc()
    shift, gauge = 0, {}
    for e in range(dem.loc_mech_start[li], dem.loc_mech_end[li]):
        col, p = n_P + int(dem.mech_of_edge[e]), float(dem.edge_probs[e])
        dets = H.indices[H.indptr[col] : H.indptr[col + 1]]
        obs = L.indices[L.indptr[col] : L.indptr[col + 1]]
        v = _mask(np.concatenate([dets, n_det + obs]))
        if p == 1.0:
            shift ^= v
        else:
            assert abs(p - 0.5) < 1e-9, f"location {li}: an edge at p = {p}"
            _add(gauge, v)
    return shift, gauge


def assert_forced_losses_land_in_their_dems(
    circuit: stim.Circuit, slots: npt.ArrayLike, shots: int
) -> None:
    """
    Sample each slot's forced loss and check every shot against its
    location's DEM: in the shift plus the gauge span, and the shots spanning
    the gauge but an erased readout's coin.

    Args:
        circuit: The noisy circuit.
        slots: The loss slots to force, one at a time.
        shots: Shots sampled per slot.

    """
    from qec_atom.simulation.full_shot_sampler.tableau_sampler import TableauSampler

    from alg_decoder import problem

    m, dem = problem.dem_map(circuit), problem.circuit_dem(circuit)
    erased = set(m.erased.tolist())
    bad = []
    for slot in np.asarray(slots, np.int64):
        li = int(m.locations.target_loc[slot])
        meas = int(m.locations.loc_meas[li])
        shift, gauge = _location_dem(dem, li)
        data = TableauSampler(
            one_loss_circuit(circuit, int(slot)), zero_meas_lost=True, seed=int(slot)
        ).sample_batch(shots)
        assert data.meas_lost[:, meas].all(), f"slot {slot}: its measurement kept"
        sampled: dict[int, int] = {}
        outside = 0
        for dets, obs in zip(data.det_values, data.obs, strict=True):
            v = _bits(dets, obs) ^ shift
            outside += bool(_reduce(gauge, v))
            _add(sampled, v)
        if outside or len(sampled) != len(gauge) - (meas in erased):
            bad.append(
                f"slot {slot} (location {li}, measurement {meas}, erased "
                f"{meas in erased}): {outside} of {shots} shots outside the DEM, "
                f"sampled rank {len(sampled)} against gauge rank {len(gauge)}"
            )
    assert not bad, "\n".join(bad)


def assert_measurements_lost_at_the_contexts_rate(
    circuit: stim.Circuit, shots: int, seed: int = 7
) -> None:
    """
    Sample the noisy circuit and compare each measurement's loss count, and
    the shots' mean count, with the context's.

    Args:
        circuit: The noisy circuit.
        shots: Shots to sample.
        seed: The sampler's seed.

    """
    from qec_atom.simulation.full_shot_sampler.tableau_sampler import TableauSampler

    from alg_decoder import problem

    dem = problem.circuit_dem(circuit)
    assert len(dem.corr_loc) and (dem.corr_p3 > 0).all()
    survive = np.ones(dem.num_measurements)
    np.multiply.at(survive, dem.loc_meas, 1.0 - dem.loc_hazard)
    for side in range(2):
        np.multiply.at(survive, dem.loc_meas[dem.corr_loc[:, side]], 1.0 - dem.corr_p3)
    q = 1.0 - survive
    lost = TableauSampler(circuit, zero_meas_lost=True, seed=seed).sample_batch(shots)
    count = lost.meas_lost.sum(axis=0)
    assert not count[q == 0].any(), "a measurement the context never loses was lost"
    on = q > 0
    z = (count[on] - shots * q[on]) / np.sqrt(shots * q[on] * (1.0 - q[on]))
    worst = int(np.abs(z).argmax())
    assert abs(z[worst]) < Z_MAX, (
        f"measurement {np.flatnonzero(on)[worst]}: z = {z[worst]:.1f}"
    )
    per_shot = lost.meas_lost.sum(axis=1)
    se = per_shot.std() / np.sqrt(shots)
    assert abs(per_shot.mean() - q.sum()) < Z_MAX * se, (per_shot.mean(), q.sum(), se)
    # the context's hazards alone (no pair loss) are far outside it
    alone = np.ones(dem.num_measurements)
    np.multiply.at(alone, dem.loc_meas, 1.0 - dem.loc_hazard)
    assert abs(per_shot.mean() - (1.0 - alone).sum()) > 10 * Z_MAX * se


@pytest.mark.parametrize("basis", ["X", "Z"])
def test_a_forced_loss_lands_in_its_locations_dem(basis: Literal["X", "Z"]) -> None:
    from alg_decoder import problem

    circuit = _steane(basis)
    m = problem.dem_map(circuit)
    slots = np.flatnonzero(m.locations.target_loc >= 0)
    assert len(m.erased) and len(slots) > 500
    assert_forced_losses_land_in_their_dems(circuit, slots, shots=40)


@pytest.mark.parametrize("basis", ["X", "Z"])
def test_measurements_are_lost_at_the_contexts_rate(basis: Literal["X", "Z"]) -> None:
    assert_measurements_lost_at_the_contexts_rate(
        _steane(basis, **HIGH_LOSS), shots=20_000
    )


@pytest.mark.slow
@pytest.mark.parametrize("basis", ["X", "Z"])
def test_a_forced_loss_lands_in_its_locations_dem_on_gross(
    basis: Literal["X", "Z"],
) -> None:
    """Sixty sampled slots and eight on erased readouts' wires."""
    from alg_decoder import problem

    circuit = _gross(basis)
    m = problem.dem_map(circuit)
    on = np.flatnonzero(m.locations.target_loc >= 0)
    on_erased = on[np.isin(m.locations.loc_meas[m.locations.target_loc[on]], m.erased)]
    rng = np.random.default_rng(2026)
    slots = np.concatenate(
        [rng.choice(on, 60, replace=False), rng.choice(on_erased, 8, replace=False)]
    )
    assert_forced_losses_land_in_their_dems(circuit, slots, shots=64)


@pytest.mark.slow
@pytest.mark.parametrize("basis", ["X", "Z"])
def test_measurements_are_lost_at_the_contexts_rate_on_gross(
    basis: Literal["X", "Z"],
) -> None:
    """3,000 shots of the noisy memory."""
    assert_measurements_lost_at_the_contexts_rate(_gross(basis), shots=3_000)
