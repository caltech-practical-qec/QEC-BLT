"""With atom loss: the weight modulo a gauge, the model's draw, shards and tables."""

from __future__ import annotations

import dataclasses
import itertools
import re
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
import stim

pytest.importorskip("numba")

from scripts.shot_weight import (
    loss_design,
    loss_model,
    loss_weight,
    report,
    store,
    weight,
)
from scripts.shot_weight.store import LossShard, Record


def _tables(
    pauli: list[tuple[list[int], list[int]]],
    loss: list[tuple[list[int], list[int]]],
    n_det: int,
    n_obs: int = 1,
) -> loss_weight.QuotientMoveSet:
    """The search's tables of mechanisms given as (detectors, observables)."""

    def matrix(columns: list[list[int]], rows: int) -> sp.csc_matrix:
        m = np.zeros((rows, len(columns)), dtype=np.uint8)
        for j, column in enumerate(columns):
            m[column, j] = 1
        return sp.csc_matrix(m)

    return loss_weight.build_quotient_move_set(
        matrix([d for d, _ in pauli], n_det),
        matrix([o for _, o in pauli], n_obs),
        matrix([d for d, _ in loss], n_det),
        matrix([o for _, o in loss], n_obs),
    )


def _search(
    tables: loss_weight.QuotientMoveSet, fired: list[int], opened: list[int]
) -> loss_weight.LossWeights:
    errors = np.zeros((1, tables.num_pauli), dtype=bool)
    errors[0, fired] = True
    gauge = np.zeros((1, len(tables.gauge_ptr) - 1), dtype=bool)
    gauge[0, opened] = True
    return loss_weight.greedy_weight(tables, errors, gauge)


def test_a_mechanism_inside_the_gauge_costs_nothing() -> None:
    # Pauli 0 flips D0 D1; the loss mechanism flips the same two detectors
    tables = _tables([([0, 1], []), ([2], [])], [([0, 1], [])], n_det=3)
    r = _search(tables, [0, 1], [0])
    assert (r.weight[0], r.absorbed[0], r.rank[0], r.in_class[0]) == (1, 1, 1, True)
    # without the loss the same mechanisms are two
    assert _search(tables, [0, 1], []).weight[0] == 2


def test_mechanisms_a_gauge_element_apart_are_one_class() -> None:
    # Pauli 0: D0; Pauli 1: D1; the loss mechanism: D0 D1
    tables = _tables([([0], []), ([1], [])], [([0, 1], [])], n_det=2)
    assert _search(tables, [0, 1], [0]).weight[0] == 0
    assert _search(tables, [0, 1], []).weight[0] == 2


def test_three_classes_that_cancel_up_to_the_gauge_merge() -> None:
    # D0, D1 and D2 D3 cancel once D0 D1 D2 D3 is a coin
    tables = _tables(
        [([0], []), ([1], []), ([2, 3], [])], [([0, 1, 2, 3], [])], n_det=4
    )
    r = _search(tables, [0, 1], [0])
    assert (r.weight[0], r.moves[0]) == (1, 1)
    assert _search(tables, [0, 1], []).weight[0] == 2
    assert _search(tables, [0, 1, 2], [0]).weight[0] == 0


def test_the_gauge_is_the_span_of_the_open_mechanisms() -> None:
    # the coins D0 D1 and D1 D2 also make D0 D2 a coin
    tables = _tables([([0, 2], []), ([3], [])], [([0, 1], []), ([1, 2], [])], n_det=4)
    r = _search(tables, [0, 1], [0, 1])
    assert (r.weight[0], r.absorbed[0], r.rank[0]) == (1, 1, 2)
    # a coin listed twice adds nothing
    tables = _tables([([0, 1], [])], [([0, 1], []), ([0, 1], [])], n_det=2)
    assert _search(tables, [0], [0, 1]).rank[0] == 1


def test_in_class_follows_the_observables_up_to_the_gauge() -> None:
    # the Pauli mechanism flips the observable, the coin on its detectors does not:
    # dropping it into the gauge changes the logical class
    tables = _tables([([0, 1], [0])], [([0, 1], [])], n_det=2)
    r = _search(tables, [0], [0])
    assert (r.weight[0], r.in_class[0]) == (0, False)
    # a coin that flips the observable with the detectors keeps the class
    tables = _tables([([0, 1], [0])], [([0, 1], [0])], n_det=2)
    assert _search(tables, [0], [0]).in_class[0]


def test_free_counts_coins_on_an_observable_alone() -> None:
    tables = _tables([([0], [])], [([0], [0]), ([0], [])], n_det=1)
    assert _search(tables, [], [0, 1]).free[0] == 1
    assert _search(tables, [], [0]).free[0] == 0


def test_a_mechanism_without_detectors_is_refused() -> None:
    with pytest.raises(ValueError, match="flips no detector"):
        _tables([([], [0])], [], n_det=1)


def test_no_loss_is_the_weight_of_the_study_without_loss() -> None:
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=5,
        rounds=5,
        after_clifford_depolarization=0.01,
        before_measure_flip_probability=0.01,
        after_reset_flip_probability=0.01,
    )
    dem = weight.noisy_dem(circuit)
    check = weight.dem_check_matrix(dem)
    det, obs, err = dem.compile_sampler(seed=5).sample(600, return_errors=True)
    expect, moves, _ = weight.greedy_weight(weight.build_move_set(check), err, det)
    # the observables of each mechanism
    lcols = [
        [t.val for t in i.targets_copy() if t.is_logical_observable_id()]
        for i in dem.flattened()
        if i.type == "error"
    ]
    logical = np.zeros((dem.num_observables, len(lcols)), dtype=np.uint8)
    for j, column in enumerate(lcols):
        logical[column, j] = 1
    none = sp.csc_matrix((check.shape[0], 0), dtype=np.uint8)
    tables = loss_weight.build_quotient_move_set(
        check, sp.csc_matrix(logical), none, sp.csc_matrix((dem.num_observables, 0))
    )
    got = loss_weight.greedy_weight(
        tables, err, sp.csr_matrix((len(err), 0), dtype=bool)
    )
    assert (got.weight == expect).all() and (got.moves == moves).all()
    assert got.in_class.all() and not got.absorbed.any() and not got.rank.any()
    assert (expect < np.asarray(err, bool).sum(1)).any()


def test_the_weight_is_never_under_the_fewest_mechanisms() -> None:
    # small random models: the greedy count against every subset of mechanisms
    rng = np.random.default_rng(11)
    n_det, n_pauli, n_loss = 7, 9, 3
    for _ in range(40):
        pauli = rng.random((n_det, n_pauli)) < 0.35
        pauli[rng.integers(n_det, size=n_pauli), np.arange(n_pauli)] = True
        loss = rng.random((n_det, n_loss)) < 0.35
        tables = loss_weight.build_quotient_move_set(
            sp.csc_matrix(pauli.astype(np.uint8)),
            sp.csc_matrix(np.zeros((1, n_pauli), np.uint8)),
            sp.csc_matrix(loss.astype(np.uint8)),
            sp.csc_matrix(np.zeros((1, n_loss), np.uint8)),
        )
        fired = rng.random(n_pauli) < 0.4
        opened = rng.random(n_loss) < 0.6
        span = {
            tuple((loss[:, opened] @ np.array(c) % 2).tolist())
            for c in itertools.product((0, 1), repeat=int(opened.sum()))
        }
        target = pauli[:, fired].sum(1) % 2
        fewest = min(
            sum(e)
            for e in itertools.product((0, 1), repeat=n_pauli)
            if tuple(((pauli @ np.array(e) + target) % 2).tolist()) in span
        )
        got = loss_weight.greedy_weight(tables, fired[None, :], opened[None, :])
        assert fewest <= got.weight[0] <= fired.sum()
        assert got.rank[0] == int(np.log2(len(span)))


def test_bernoulli_rows_draw_each_column_at_its_rate() -> None:
    rng = np.random.default_rng(3)
    p = np.array([0.0, 0.02, 0.02, 0.3, 1.0, 0.02])
    n = 20_000
    rows, cols = loss_model._bernoulli_rows(rng, n, p)
    assert rows.min() >= 0 and rows.max() < n
    assert len(set(zip(rows.tolist(), cols.tolist(), strict=True))) == len(rows)
    share = np.bincount(cols, minlength=len(p)) / n
    assert share[0] == 0 and share[4] == 1
    assert np.abs(share[[1, 2, 5]] - 0.02).max() < 0.004
    assert abs(share[3] - 0.3) < 0.012


def _wires(
    slot_p: list[float],
    pair_slots: list[tuple[int, int]] | None = None,
    pair_p: list[float] | None = None,
) -> loss_model.LossDem:
    """
    A model of two wires: slots 0 and 1 lose wire A's atom (locations 0 and 1,
    heralded by measurement 0), slot 2 wire B's (location 2, measurement 1),
    and slot 3 an atom no measurement heralds.
    """
    none = sp.csc_matrix((0, 0), dtype=np.uint8)
    return loss_model.LossDem(
        context=None,
        pauli_dem=stim.DetectorErrorModel(),
        pauli_check=none,
        pauli_obs=none,
        loss_check=none,
        loss_obs=none,
        loc_ptr=np.zeros(4, dtype=np.int64),
        loc_mech=np.zeros(0, dtype=np.int64),
        loc_meas=np.array([0, 0, 1], dtype=np.int64),
        slot_loc=np.array([0, 1, 2, -1], dtype=np.int64),
        slot_p=np.array(slot_p, dtype=np.float64),
        pair_p=np.array(pair_p or [], dtype=np.float64),
        pair_slots=np.array(pair_slots or [], dtype=np.int64).reshape(-1, 2),
        num_measurements=2,
    )


def test_an_atom_lost_at_two_slots_of_its_wire_counts_once() -> None:
    # every shot hits slots 0 and 1 of wire A: its first loss is the location,
    # and the shot lost one atom
    sampler = loss_model.LossSampler(_wires([1.0, 1.0, 0.0, 0.0]), seed=1)
    locs, atoms = sampler.locations(3)
    assert locs.toarray().tolist() == [[True, False, False]] * 3
    assert atoms.tolist() == [1, 1, 1]
    # slot 1 alone and in a pair with slot 2 (wire B), and slot 3 of no wire:
    # two atoms lost; the slot with no location opens nothing and is not counted
    model = _wires([0.0, 1.0, 0.0, 1.0], pair_slots=[(1, 2)], pair_p=[1.0])
    locs, atoms = loss_model.LossSampler(model, seed=1).locations(3)
    assert locs.toarray().tolist() == [[False, True, True]] * 3
    assert atoms.tolist() == [2, 2, 2]


def test_design_bins_and_rates() -> None:
    assert loss_design.bins() == list(range(loss_design.W_LOW, loss_design.W_HIGH, 5))
    rates = [loss_design.rate(lo) for lo in loss_design.bins()]
    assert rates == sorted(rates) and 0.0005 < rates[0] and rates[-1] < 0.005
    assert loss_design.tag("X", 50).startswith("gross144_x_r12_onebit4_loss0.003")
    # the two designs name their shards apart
    assert store.shard_name("Z", 50, 0, 2, loss_design) != store.shard_name(
        "Z", 50, 0, 2
    )


def _loss_shard(root: Path, lo: int, start: int, stop: int) -> Path:
    """A shard whose shot i holds i locations (atoms lost), at most 22."""
    n = (stop - start) * loss_design.BIN
    name = store.shard_name("Z", lo, start, stop, loss_design)
    rng = np.random.default_rng(start)
    path = root / "shots" / f"{name}.npz"
    atoms = np.minimum(np.arange(n), 22)
    LossShard(
        det=rng.random((n, 13)) < 0.3,
        obs=np.zeros((n, 3), dtype=bool),
        pauli=sp.csr_matrix(rng.random((n, 29)) < 0.1),
        weight=np.tile(np.arange(lo, lo + loss_design.BIN), stop - start),
        drawn=np.full(n, lo + 2),
        meta={"name": name, "basis": "Z", "weight_bin": lo, "rounds": [start, stop]},
        lost=rng.random((n, 17)) < 0.2,
        locations=sp.csr_matrix(np.arange(23) < atoms[:, None]),
        coins=sp.csr_matrix(rng.random((n, 11)) < 0.2),
        atoms=atoms,
        absorbed=np.ones(n, dtype=np.int64),
        in_class=np.arange(n) % 2 == 0,
    ).save(path)
    return path


def test_loss_shard_round_trip(tmp_path: Path) -> None:
    path = _loss_shard(tmp_path, 50, 0, 2)
    assert store.bin_shards(tmp_path, "Z", 50, loss_design) == [path]
    assert store.bin_shards(tmp_path, "Z", 50) == []
    back = LossShard.load(path)
    rng = np.random.default_rng(0)
    n = 2 * loss_design.BIN
    assert (back.det == (rng.random((n, 13)) < 0.3)).all()
    rng.random((n, 29))
    assert (back.lost == (rng.random((n, 17)) < 0.2)).all()
    assert back.locations.shape == (n, 23) and back.coins.shape == (n, 11)
    assert back.atoms.tolist() == list(range(n)) and back.absorbed.tolist() == [1] * n
    assert back.in_class.tolist() == [i % 2 == 0 for i in range(n)]
    assert back.meta["n_meas"] == 17 and back.meta["n_loss"] == 11


def test_a_shard_counts_its_atoms_lost_by_its_locations(tmp_path: Path) -> None:
    path = _loss_shard(tmp_path, 50, 0, 2)
    n = 2 * loss_design.BIN
    # a shard whose field `atoms` holds another count: it is not read
    with np.load(path) as z:
        arrays = dict(z)
    np.savez_compressed(path, **{**arrays, "atoms": np.full(n, 99, dtype=np.int64)})
    rows = list(range(n))
    shard_atoms = store.shard_atoms(path)
    assert shard_atoms is not None and shard_atoms.tolist() == rows
    back = LossShard.load(path)
    assert back.atoms.tolist() == rows
    # a shard is written with the count of its locations, and no other
    with pytest.raises(ValueError, match="locations each shot holds"):
        dataclasses.replace(back, atoms=back.atoms + 1).save(tmp_path / "other.npz")
    back.save(path)
    with np.load(path) as z:
        assert z["atoms"].tolist() == rows


def test_ml_first_takes_the_sure_shots_from_the_ml() -> None:
    # six shots: the ML sure on 0 to 2; stages 0 and 1 accept, -1 none
    b = report.Bin(
        lo=50,
        p=0.003,
        stop=None,
        ml_wrong=np.array([0, 1, 0, 0, 1, 1], bool),
        ml_sure=np.array([1, 1, 1, 0, 0, 0], bool),
        bp_wrong=np.array([1, 0, 0, 1, 0, 0], bool),
        stage=np.array([0, 1, -1, 0, 1, -1]),
        num_stages=2,
    )
    # BP then ML: shots 0 and 3 are wrong accepts, shot 5 is the ML's
    assert b.then_ml(2).tolist() == [True, False, False, True, False, True]
    # ML first: the sure shots 0 to 2 are the ML's (wrong on 1), the rest as before
    assert b.ml_first(2).tolist() == [False, True, False, True, False, True]
    # with no stage kept both are the ML alone
    assert b.ml_first(0).tolist() == b.then_ml(0).tolist() == b.ml_wrong.tolist()
    rows = report.stage_rows("Z", [b], ["s0", "s1"])
    assert [r["ml_first_n"] for r in rows] == [3, 4, 3]
    assert [r["accepts_after_ml"] for r in rows] == [0, 1, 1]
    assert [r["wrong_accepts_after_ml"] for r in rows] == [0, 1, 0]
    (row,) = report.bin_rows("Z", [b])
    assert (row["ml_bp_ml_n"], row["ml_sure"], row["ml_sure_wrong"]) == (3, 3, 1)


def _record(root: Path, name: str, path: Path, n: int, **meta: object) -> None:
    """A record of a shard's every shot: right, accepted by "A" (the ML: "ml")."""
    base = {"shard": path.stem, "config": "vote", "decoder_digest": "d1"}
    base |= {"checkpoint": "c", "margin": 5.0} if name == "ml" else {}
    Record(
        name,
        np.zeros((n, 3), dtype=bool),
        np.zeros(n, dtype=bool),
        np.array(["ml" if name == "ml" else "A"] * n, dtype="U32"),
        np.full(n, -1, dtype=np.int32),
        np.ones(n, dtype=bool),
        {**base, **meta},
    ).save(root / "records" / name / path.name)


def test_tables_of_the_loss_design(tmp_path: Path) -> None:
    path = _loss_shard(tmp_path, 50, 0, 2)
    n = 2 * loss_design.BIN
    for name in ("ml", "vote"):
        _record(tmp_path, name, path, n)
    # the design counts 20,000 rounds a bin: two rounds make an interim table only
    with pytest.raises(ValueError, match="2 of 20000 rounds"):
        report.table(tmp_path, "Z", ["A"], loss_design, "vote")
    (b,) = report.table(tmp_path, "Z", ["A"], loss_design, "vote", partial=True)
    assert (b.lo, b.shots, b.p, b.stop) == (50, n, loss_design.rate(50), None)
    assert b.atoms is not None and b.atoms.tolist() == list(range(n))
    assert report.table(tmp_path, "Z", ["A"]) == []
    (pool,) = report.pooled([[b], [b]])
    assert pool.atoms is not None and pool.atoms.size == 2 * n


def _two_shards(root: Path, cuts: list[tuple[int, int]]) -> list[Path]:
    paths = [_loss_shard(root, 50, a, b) for a, b in cuts]
    for path, (a, b) in zip(paths, cuts, strict=True):
        for name in ("ml", "vote"):
            _record(root, name, path, (b - a) * loss_design.BIN)
    return paths


def test_a_bin_counts_exactly_its_target_rounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(loss_design.TARGET_ROUNDS, 50, 2)
    _two_shards(tmp_path, [(0, 2), (2, 4)])
    (b,) = report.table(tmp_path, "Z", ["A"], loss_design, "vote")
    assert (b.shots, b.stop) == (2 * loss_design.BIN, "shots")


def test_a_bin_refuses_overlapping_shards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # shards cut two ways: 0-2 then 1-3 would drop or double rounds
    monkeypatch.setitem(loss_design.TARGET_ROUNDS, 50, 3)
    _two_shards(tmp_path, [(0, 2), (1, 3)])
    with pytest.raises(ValueError, match="overlap or one is missing"):
        report.table(tmp_path, "Z", ["A"], loss_design, "vote")


def test_a_bin_refuses_records_of_another_decoder_or_shard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(loss_design.TARGET_ROUNDS, 50, 4)
    first, second = _two_shards(tmp_path, [(0, 2), (2, 4)])
    _record(tmp_path, "vote", second, 2 * loss_design.BIN, decoder_digest="d2")
    with pytest.raises(ValueError, match="more than one decoder"):
        report.table(tmp_path, "Z", ["A"], loss_design, "vote")
    _record(tmp_path, "vote", second, 2 * loss_design.BIN, decoder_tree="abc")
    _record(tmp_path, "vote", first, 2 * loss_design.BIN, decoder_tree="def")
    with pytest.raises(ValueError, match="more than one decoder"):
        report.table(tmp_path, "Z", ["A"], loss_design, "vote")
    _record(tmp_path, "vote", first, 2 * loss_design.BIN, shard="weight_b050_other")
    with pytest.raises(ValueError, match="record is not"):
        report.table(tmp_path, "Z", ["A"], loss_design, "vote")


def test_a_bin_is_split_at_its_median_of_atoms_lost() -> None:
    # six shots; the median of the atoms lost is 3.5: shots 0, 1, 3 lost fewer
    b = report.Bin(
        lo=50,
        p=0.003,
        stop=None,
        ml_wrong=np.array([0, 1, 0, 0, 1, 1], bool),
        ml_sure=np.array([1, 1, 1, 0, 0, 0], bool),
        bp_wrong=np.array([1, 0, 0, 1, 0, 0], bool),
        stage=np.array([0, 1, -1, 0, 1, -1]),
        num_stages=2,
        atoms=np.array([1, 2, 9, 3, 4, 8]),
    )
    fewer, more = report.atom_rows("Z", [b])
    assert (fewer["half"], more["half"]) == ("fewer", "more")
    assert (fewer["median"], fewer["shots"], more["shots"]) == (3.5, 3, 3)
    assert (fewer["atoms"], more["atoms"]) == (2.0, 7.0)
    assert (fewer["ml_n"], more["ml_n"]) == (1, 2)
    # the halves add up to the bin's own row
    (row,) = report.bin_rows("Z", [b])
    for key in ("ml_n", "bp_ml_n", "ml_bp_ml_n", "wrong_accepts", "unaccepted"):
        assert fewer[key] + more[key] == row[key]
    assert (fewer["bp_ml_n"], more["bp_ml_n"]) == (2, 1)
    # loss-free shots have no such split
    assert report.atom_rows("Z", [dataclasses.replace(b, atoms=None)]) == []


@pytest.mark.slow
def test_the_model_draws_shots_its_labels_reproduce() -> None:
    pytest.importorskip("alg_decoder")
    model = loss_model.LossDem.of(loss_model.experiment("Z", 0.002).circuit)
    batch = loss_model.LossSampler(model, seed=7).sample(300)
    loss_model.check_batch(model, batch)
    # a flag for every location, at most one location a wire, one atom each
    assert (batch.lost.sum(1) == np.diff(batch.locations.indptr)).all()
    assert (batch.atoms == np.diff(batch.locations.indptr)).all()
    # the same seed gives the same shots; a pair event loses two atoms
    again = loss_model.LossSampler(model, seed=7).sample(300)
    assert (again.det == batch.det).all() and (again.lost == batch.lost).all()
    found = loss_weight.greedy_weight(model.move_set(), batch.pauli, batch.gauge)
    assert (found.weight <= np.diff(batch.pauli.indptr)).all()
    assert (found.rank <= np.diff(batch.gauge.indptr)).all() and not found.free.any()
    # with its coins taken out, a shot's detectors are its Pauli mechanisms'
    plain = batch.det ^ loss_model._flips(batch.coins, model.loss_check)
    assert (plain == loss_model._flips(batch.pauli, model.pauli_check)).all()


@pytest.mark.slow
@pytest.mark.parametrize("basis", ["Z", "X"])
def test_every_loss_slot_of_the_design_has_a_location(basis: str) -> None:
    # every atom the design's circuits can lose is measured afterwards: no slot
    # goes uncounted among the atoms lost
    pytest.importorskip("alg_decoder")
    lo = loss_design.W_LOW
    model = loss_model.LossDem.of(loss_design.experiment(basis, lo).circuit)
    assert len(model.slot_loc) and (model.slot_loc >= 0).all()


@pytest.mark.parametrize("basis", ["Z", "X"])
def test_a_wire_of_the_design_holds_one_atom(basis: str) -> None:
    # a wire ends at a measurement; the design's circuits reset a qubit after
    # each measurement before its next loss slot, so a wire's slots sit on one
    # atom and the locations a shot holds are the atoms it lost
    pytest.importorskip("alg_decoder")
    from alg_decoder.dem_tools.circuit_to_map import circuit as dem_circuit

    tags = dict.fromkeys(("I_ERROR", "II_ERROR"), "s")
    tags |= dict.fromkeys(dem_circuit.MEASURE, "M")
    tags |= dict.fromkeys(("R", "RX", "RY"), "R")
    order: dict[int, str] = {}
    circuit = loss_design.experiment(basis, loss_design.W_LOW).circuit
    for instruction in dem_circuit.read(circuit):
        tag = tags.get(instruction.name, "")
        for target in instruction.targets_copy() if tag else ():
            seen = order.get(target.value, "")
            if not (tag == "s" and seen.endswith("s")):
                order[target.value] = seen + tag
    assert order and all(re.fullmatch("(RsM)+", seen) for seen in order.values())


def _loss_bin(
    lo: int, rounds: int, atoms: list[int], ml_wrong: list[int]
) -> report.Bin:
    n = rounds * loss_design.BIN
    wrong = np.zeros(n, dtype=bool)
    wrong[ml_wrong] = True
    return report.Bin(
        lo=lo,
        p=lo / 1e4,
        stop="shots",
        ml_wrong=wrong,
        ml_sure=np.zeros(n, dtype=bool),
        bp_wrong=np.zeros(n, dtype=bool),
        stage=np.zeros(n, dtype=np.int64),
        num_stages=1,
        atoms=np.array(atoms, dtype=np.int64),
    )


def test_shots_regroup_by_weight_plus_a_share_of_the_atoms_lost() -> None:
    # one round a bin: weights 20..24 and 25..29; with half an atom a weight,
    # a shot of weight w that lost a atoms has the combined weight w + a / 2
    low = _loss_bin(20, 1, [0, 8, 9, 20, 2], [1])
    high = _loss_bin(25, 1, [0, 1, 6, 5, 2], [0, 4])
    assert report.shot_weights(high, loss_design).tolist() == [25, 26, 27, 28, 29]
    got = report.combined([low, high], 0.5, loss_design, min_shots=1)
    # combined: 20, 25, 26.5, 33, 25 | 25, 26.5, 30, 30.5, 30
    assert [(b.lo, b.shots) for b in got] == [(20, 1), (25, 5), (30, 4)]
    mid = got[1]
    assert mid.stop is None and mid.atoms is not None
    assert sorted(mid.atoms.tolist()) == [0, 1, 2, 8, 9]
    # a shot keeps its record: the wrong shots are weight 21 and weights 25, 29
    assert [int(b.ml_wrong.sum()) for b in got] == [0, 2, 1]
    # and its rate: a combined bin carries the mean rate of its shots
    assert mid.p == pytest.approx((3 * 0.0020 + 2 * 0.0025) / 5)
    # a bin under the floor is left out; the plain weight is share 0
    assert [b.lo for b in report.combined([low, high], 0.5, loss_design, 4)] == [25, 30]
    plain = report.combined([low, high], 0.0, loss_design, min_shots=1)
    assert [(b.lo, b.shots) for b in plain] == [(20, 5), (25, 5)]
    # the memories pool by the combined bins both have
    assert [b.lo for b in report.pooled([got, got[1:]])] == [25, 30]
    with pytest.raises(ValueError, match="atoms lost"):
        report.combined([dataclasses.replace(low, atoms=None)], 0.5, loss_design)


def test_a_combined_bin_takes_equal_rounds_from_the_bins_that_feed_it() -> None:
    # one bin feeds each combined bin: all its rounds
    long = _loss_bin(20, 3, [0] * 15, [7])
    short = _loss_bin(25, 1, [0] * 5, [])
    got = report.combined([long, short], 0.5, loss_design, min_shots=1)
    assert [(b.lo, b.shots, int(b.ml_wrong.sum())) for b in got] == [
        (20, 15, 1),
        (25, 5, 0),
    ]
    # the long bin's shots lost 10 atoms (+5): both bins feed 25, one round each,
    # so its failure in round 1 (shot 7) is left out
    long = _loss_bin(20, 3, [10] * 15, [7])
    got = report.combined([long, short], 0.5, loss_design, min_shots=1)
    assert [(b.lo, b.shots, int(b.ml_wrong.sum())) for b in got] == [(25, 10, 0)]


def test_the_cost_of_a_lost_atom_is_fitted_inside_bins() -> None:
    # failure odds rise by e^0.2 a mechanism and e^0.1 an atom: one atom costs
    # half a mechanism, whatever constant a bin adds
    rng = np.random.default_rng(3)
    bins = []
    for lo, shift in ((40, -9.0), (45, -11.5)):
        rounds = 8000
        n = rounds * loss_design.BIN
        atoms = rng.poisson(40, n)
        w = lo + np.arange(n) % loss_design.BIN
        p_fail = 1 / (1 + np.exp(-(shift + 0.2 * (w - lo) + 0.1 * atoms + 4.0)))
        b = _loss_bin(lo, rounds, atoms.tolist(), [])
        bins.append(dataclasses.replace(b, ml_wrong=rng.random(n) < p_fail))
    rows = report.atom_cost("Z", bins, loss_design)
    ml = next(r for r in rows if r["decoder"] == "ml")
    assert ml["bins"] == [40, 45] and ml["shots"] == 80_000
    assert ml["odds_per_mechanism"] == pytest.approx(np.exp(0.2), rel=0.03)
    assert ml["odds_per_atom"] == pytest.approx(np.exp(0.1), rel=0.01)
    assert abs(ml["atom_cost"] - 0.5) < 3 * ml["atom_cost_se"] < 0.15
    # the cascade accepts every shot and is never wrong: nothing else to fit
    assert [r["decoder"] for r in rows] == ["ml"]


@pytest.mark.parametrize("name", ["weight", "loss_design"])
def test_the_written_out_rate_fit_is_the_fit(name: str) -> None:
    # written out so that every machine takes the same rates (a fit's last bit varies)
    import importlib

    design = importlib.import_module(f"scripts.shot_weight.{name}")
    weights, rates = list(design.MEAN_WEIGHT.values()), list(design.MEAN_WEIGHT)
    slope, intercept = np.polyfit(weights, rates, 1)
    assert design.SLOPE == pytest.approx(slope, rel=1e-12)
    assert design.INTERCEPT == pytest.approx(intercept, rel=1e-12)
