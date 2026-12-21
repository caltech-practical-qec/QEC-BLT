"""
The exact model with every class (`scripts.prior_mismatch.complete`): a
shot's new classes, the extended context, and priors on it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("alg_decoder.dem_tools")
pytest.importorskip("qec_atom.simulation.loss_writer.loss_writer")

from scripts.prior_mismatch import complete, losses, oracle, points

REPO = Path(__file__).resolve().parents[3]


def _caught(point):
    """Shots of the repetition code that lose one data atom and hold a new class."""
    m = point.model
    data = np.flatnonzero(m.loc_meas[m.target_loc] >= m.loc_meas.max() - 2)
    shots = []
    for slot in data.tolist():
        shot = point.models(losses.LossEvents(np.array([slot]), np.zeros(0, np.int64)))
        if point.shift(shot).new:
            shots.append(shot)
    assert shots
    return shots


def test_new_classes_are_the_shift_new_by_a_mechanism_of_the_exact_model(
    repetition_point,
):
    _, point, _ = repetition_point
    for shot in _caught(point):
        new = point.shift(shot).new
        got = complete.new_classes(point, shot)
        assert len(got) == len(new)
        exact = dict(shot.exact)
        for sig, p in got:
            assert sig in exact  # a raw signature of the exact model
            assert new[shot.span.reduce(sig)] == p


def test_no_new_class_on_the_surface_code(surface_point):
    _, point, _ = surface_point
    rng = np.random.default_rng(3)
    for _ in range(4):
        shot = point.models(point.sites.draw(rng, 2.0))
        assert complete.new_classes(point, shot) == []


def test_pack_round_trips_and_columns_sort_once():
    bits = 70
    sigs = [1, 1 << 69, 5, 1]
    rows = complete.pack(sigs, bits)
    back = complete.unpack(rows, bits)
    for s, row in zip(sigs, back, strict=True):
        assert sum(int(b) << t for t, b in enumerate(row)) == s
    ext = complete.columns([rows[:2], rows[2:], rows[:0]])
    assert len(ext) == 3 and complete.digest(ext) == complete.digest(ext.copy())
    assert [r.tobytes() for r in ext] == sorted({r.tobytes() for r in rows})
    with pytest.raises(ValueError, match="past"):
        complete.pack([1 << 70], bits)


def test_extend_puts_the_classes_between_ours_and_the_loss_mechanisms(
    repetition_point,
):
    from alg_decoder.dem_tools.context import derive_twin_pairs

    _, point, ctx = repetition_point
    shots = _caught(point)
    bits = ctx.num_detectors + ctx.num_observables
    ext = complete.columns(
        [
            complete.pack([s for s, _ in complete.new_classes(point, x)], bits)
            for x in shots
        ]
    )
    wide = complete.extend(ctx, ext)
    n_p, k = ctx.num_mech_pauli, len(ext)
    assert (wide.num_mech_pauli, wide.num_mech) == (n_p + k, ctx.num_mech + k)
    h, w = ctx.H_csr.toarray(), wide.H_csr.toarray()
    lo, wl = ctx.L_csr.toarray(), wide.L_csr.toarray()
    assert np.array_equal(w[:, :n_p], h[:, :n_p]) and np.array_equal(
        w[:, n_p + k :], h[:, n_p:]
    )
    assert np.array_equal(wl[:, :n_p], lo[:, :n_p]) and np.array_equal(
        wl[:, n_p + k :], lo[:, n_p:]
    )
    signs = complete.unpack(ext, bits)
    assert np.array_equal(w[:, n_p : n_p + k].T, signs[:, : ctx.num_detectors])
    assert np.array_equal(wl[:, n_p : n_p + k].T, signs[:, ctx.num_detectors :])
    assert (
        wide.pauli_llr[n_p:] == oracle.LIVE_MAX
    ).all()  # off, but live: the decoder takes no frozen prior
    assert np.array_equal(wide.twin_pairs, derive_twin_pairs(wide))
    assert ctx.num_mech_pauli == n_p  # the point's own is not changed


def test_priors_on_the_extended_context_hold_the_extension_frozen(surface_point):
    """
    An arm's priors on the extended context are its priors on the point's own
    with the extension's columns off (the largest live prior) between: the
    identity Eall's anchor checks on the card.
    """
    _, point, ctx = surface_point
    rng = np.random.default_rng(2)
    shots = [point.models(point.sites.draw(rng, 2.0)) for _ in range(5)]
    block = oracle.Block.of([oracle.entries(point, s) for s in shots])
    bits = ctx.num_detectors + ctx.num_observables
    ext = complete.columns([complete.pack([3, 1 << 7, 12], bits)])
    wide = complete.extend(ctx, ext)
    n_p, k = ctx.num_mech_pauli, len(ext)
    for m, kk in ((0, 0.0001), (1, 1), (16, 16)):
        own, widened = block.priors(ctx, m, kk), block.priors(wide, m, kk)
        assert np.array_equal(widened[:, :n_p], own[:, :n_p])
        assert (widened[:, n_p : n_p + k] == oracle.LIVE_MAX).all()
        assert np.array_equal(widened[:, n_p + k :], own[:, n_p:])


def test_turn_on_gives_each_class_its_probability():
    llr = np.full((3, 10), oracle.BIG_LLR, dtype=np.float32)
    out = complete.turn_on(llr, 4, [[], [(1, 0.01)], [(2, 0.01), (2, 0.02)]])
    assert (out[0] == oracle.BIG_LLR).all()
    assert out[1, 5] == pytest.approx(np.log(0.99 / 0.01), rel=1e-6)
    both = 0.01 + 0.02 - 2 * 0.01 * 0.02  # one column: independent events
    assert out[2, 6] == pytest.approx(np.log((1 - both) / both), rel=1e-6)
    assert (np.delete(out[1], 5) == oracle.BIG_LLR).all()


def test_a_stored_x_block_scans_to_its_counts():
    """
    The shots of a stored X block that hold a new class, drawn again: the
    block's own data, and as many classes as its `stats` say (skipped
    without the run's data).
    """
    pytest.importorskip("qec_atom.simulation.full_shot_sampler.tableau_sampler")
    from scripts.prior_mismatch import oracle_arms

    basis, per = "X", 0.003
    point_dir = REPO / points.ROOT / "oracle" / "fig2" / points.tag(basis, per)
    dem = REPO / points.dem_dir(basis, per)
    blocks = sorted(point_dir.glob("block_*.npz"))
    if not blocks or not (dem / "noisy_circuit.stim").exists():
        pytest.skip("the study's run data are not on this host")
    path = next(p for p in blocks if (np.load(p)["stats"][:, 3] > 0).any())
    prep = json.loads((point_dir / "prep.json").read_text())
    oracle_arms._init_scan(str(dem))
    out = Path(pytest.importorskip("tempfile").mkdtemp()) / path.name
    task = (
        str(path),
        str(out),
        basis,
        per,
        float(prep["loss_scale"]),
        int(prep["seed"]),
    )
    oracle_arms._scan_block(task)
    z, counts = np.load(out), np.load(path)["stats"][:, 3]
    assert np.array_equal(np.diff(z["new_ptr"]), counts)
    assert len(z["new_sig"]) == len(z["new_p"]) == counts.sum() > 0
    assert (z["new_p"] > 0).all() and (z["new_p"] < 0.5).all()


def test_a_decode_refuses_an_arm_of_another_decoder(tmp_path, monkeypatch):
    import argparse

    from scripts.prior_mismatch import oracle_arms

    made = {
        "cascade": "c",
        "decoder_digest": "d1",
        "decoder_commit": "x",
        "decoder_dirty": False,
    }
    monkeypatch.setattr(oracle_arms, "root", lambda args: tmp_path)
    monkeypatch.setattr(oracle_arms, "arms_root", lambda args: tmp_path / "c")
    monkeypatch.setattr(oracle_arms, "provenance", lambda args: dict(made))
    monkeypatch.setattr(oracle_arms, "_arm_decoder", lambda *a, **k: None)
    args = argparse.Namespace(arm="E", block_range=None, group=1, batch=1, cut=[])
    out = tmp_path / "c" / "arm_E"
    out.mkdir(parents=True)
    (out / "decode.json").write_text(json.dumps({**made, "decoder_digest": "d0"}))
    with pytest.raises(SystemExit, match="another decoder"):
        oracle_arms.run_decode(args)
    (out / "decode.json").write_text(
        json.dumps({**made, "commit": "another study commit"})
    )
    oracle_arms.run_decode(args)  # the same decoder: no block to decode, done
