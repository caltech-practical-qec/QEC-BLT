"""
How the shots of a point's prepared blocks are seeded (`points.shot_key`,
`oracle_arms.prep_seeding`): under "point" the memories and the rates draw
apart and no shot of a point repeats; under "shared", the study's first
blocks, the memories and rates share their draws; a stored block of the
paper's figure regenerates.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pytest
import stim

from scripts.prior_mismatch import census, losses, points

SEED = 20261119


def _sites() -> losses.LossSites:
    """400 atoms, each with a 1% loss slot and, in pairs, a 1% pair loss."""
    atoms = " ".join(map(str, range(400)))
    return losses.LossSites.of(
        stim.Circuit(f"R {atoms}\nI_ERROR(0.01) {atoms}\nII_ERROR(0.01) {atoms}")
    )


def _draw(seeding, basis, per, block, shot, scale=1.0):
    key = points.shot_key(seeding, SEED, basis, per, block, shot)
    events = _sites().draw(census.shot_rng(*key), scale)
    return set(events.slots.tolist()), set(events.pairs.tolist())


def test_shared_keys_are_the_first_blocks_and_ignore_the_point():
    for basis in points.BASES:
        for per in (0.002, 0.003):
            assert points.shot_key("shared", SEED, basis, per, 7, 3) == (SEED, 7, 3)
    assert points.shot_key("point", SEED, "X", 0.0025, 7, 3) == (SEED, 1, 2500, 7, 3)
    with pytest.raises(ValueError, match="seeding"):
        points.shot_key("other", SEED, "Z", 0.002, 0, 0)
    with pytest.raises(ValueError, match="1e-6"):
        points.shot_key("point", SEED, "Z", 0.0020005, 0, 0)


def test_x_and_z_at_one_rate_draw_apart_only_under_point():
    same = {
        seeding: sum(
            _draw(seeding, "Z", 0.002, 0, s) == _draw(seeding, "X", 0.002, 0, s)
            for s in range(50)
        )
        for seeding in points.SEEDINGS
    }
    assert same == {"shared": 50, "point": 0}


def test_two_rates_are_nested_only_under_shared():
    # the rate's loss probabilities scale with it: 0.3% is 1.5 times 0.2%
    def nested(seeding):
        out = []
        for s in range(50):
            lo = _draw(seeding, "Z", 0.002, 0, s)
            hi = _draw(seeding, "Z", 0.003, 0, s, scale=1.5)
            out.append(lo[0] <= hi[0] and lo[1] <= hi[1])
        return sum(out)

    assert nested("shared") == 50
    assert nested("point") < 5


def test_shots_of_a_point_never_repeat():
    first = {}
    for seeding in points.SEEDINGS:
        for block in range(4):
            for s in range(250):
                key = points.shot_key(seeding, SEED, "Z", 0.002, block, s)
                first[(seeding, block, s)] = int(census.shot_rng(*key).integers(2**63))
    # every shot of a point, under either seeding, starts its own stream: the
    # new blocks do not repeat a shot of the first ones either
    assert len(set(first.values())) == len(first)


def _args(seeding=None, mix=False):
    return argparse.Namespace(seeding=seeding, mix_seeding=mix)


def test_prep_resumes_a_point_under_its_own_seeding(tmp_path):
    pytest.importorskip("qec_atom.evaluation.metrics")
    from scripts.prior_mismatch import oracle_arms

    assert oracle_arms.prep_seeding(_args(), tmp_path) == "point"  # a new point
    np.savez(tmp_path / "block_00000.npz", obs=np.zeros((2, 1), bool))  # fig2's
    assert oracle_arms.prep_seeding(_args(), tmp_path) == "shared"
    with pytest.raises(SystemExit, match="mix two seedings"):
        oracle_arms.prep_seeding(_args("point"), tmp_path)
    assert oracle_arms.prep_seeding(_args("point", mix=True), tmp_path) == "point"
    np.savez(tmp_path / "block_00001.npz", seeding=np.array("point"))
    with pytest.raises(SystemExit, match="pass --seeding"):
        oracle_arms.prep_seeding(_args(), tmp_path)


#: Shots 0 and 1 of block 9 of the paper figure's Z memory at the stored rate
#: 0.004: their packed data and oracle entries (the column indices as int32, the
#: LLRs as the float32 the decoder takes) and the block's seeding and seed.
STORED = Path(__file__).resolve().parent / "data" / "fig3_z0.004_block9_shots0-1.npz"


@pytest.mark.slow
def test_a_stored_block_of_the_figure_regenerates(tmp_path):
    """
    Two shots of a stored block of the paper's figure, drawn again from the
    point's circuit under the block's seeding: the same losses, detection
    events and observables bit for bit, and the same oracle entries, the LLRs
    to the float32 the decoder is handed (they move in the last float64 bits).
    """
    pytest.importorskip("alg_decoder.dem_tools")
    pytest.importorskip("qec_atom.simulation.full_shot_sampler.tableau_sampler")
    from scripts.prior_mismatch import oracle, oracle_arms

    fx = np.load(STORED)
    basis, per, block = str(fx["basis"]), float(fx["per"]), int(fx["block"])
    assert str(fx["seeding"]) == "point" and int(fx["seed"]) == SEED
    point = census.Point.load(points.write_circuit(basis, per, tmp_path).parent)
    stored = oracle.Block.load(fx)
    for s in range(len(fx["obs"])):
        key = points.shot_key("point", SEED, basis, per, block, s)
        shot, data = oracle_arms.draw_shot(point, census.shot_rng(*key), 1.0)
        n_det, n_meas = len(data.det_values[0]), len(shot.meas_lost)
        det = np.unpackbits(fx["det"][s])[:n_det].astype(bool)
        lost = np.unpackbits(fx["lost"][s])[:n_meas].astype(bool)
        assert np.array_equal(np.asarray(data.det_values[0], bool), det)
        assert np.array_equal(shot.meas_lost, lost)
        assert np.array_equal(np.asarray(data.obs[0], bool), fx["obs"][s])
        again = oracle.Block.of([oracle.entries(point, shot, allow_new=True)])
        want = stored.take(s, s + 1).arrays()
        for name, arr in again.arrays().items():
            assert np.array_equal(arr.astype(want[name].dtype), want[name]), name
