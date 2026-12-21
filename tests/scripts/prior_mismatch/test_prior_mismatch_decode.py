"""
The arms' decode a segment at a time (`scripts.prior_mismatch.decode`),
on a fake cascade: no card needed. The decode on a real one is checked by
`scripts/prior_mismatch/oracle_arms.py anchor`.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("alg_decoder.dem_tools")
pytest.importorskip("qec_atom.simulation.loss_writer.loss_writer")

from scripts.prior_mismatch import decode, oracle

N_STAGES = 7


class FakeArm:
    """
    A cascade whose stage s accepts exactly the shots of level s. A shot's
    level and its identity are written in its detector values, so a decode
    can tell which shot each row is and check the priors it was handed.
    """

    def __init__(self, ctx, priors=None):
        self.ctx, self.priors, self.asked = ctx, priors, []

    def decode(self, det, lost, llr, segment=decode.WHOLE):
        lo, hi = segment
        hi = N_STAGES if hi is None else hi
        level, ident = det[:, 0].astype(int), det[:, 1].astype(int)
        self.asked.append((segment, sorted(ident.tolist())))
        if self.priors is not None:
            assert np.array_equal(llr, self.priors[ident])
        took = (level >= lo) & (level < hi)
        stage = np.char.add("stage", level.astype(str))
        return SimpleNamespace(
            obs=np.where(took[:, None], det[:, 2:4] > 0, False),
            result=SimpleNamespace(
                accept_tier=np.where(took, stage, "none"),
                accept_iters=np.where(took, 10 * level, -1),
            ),
        )


def _blocks(ctx, entries, sizes, rng):
    """
    Blocks of fake shots: byte 0 the level (some past the last stage), byte
    1 the shot's number over all blocks, bytes 2-3 its 'observables'.
    """
    n_det, n_meas = int(ctx.num_detectors), int(ctx.num_measurements)
    blks, first = [], 0
    for size in sizes:
        det = np.zeros((size, n_det), dtype=np.uint8)
        det[:, 0] = rng.integers(0, N_STAGES + 2, size)
        det[:, 1] = np.arange(first, first + size)
        det[:, 2:4] = rng.integers(0, 2, (size, 2))
        blk = {
            "det": det,
            "lost": np.zeros((size, n_meas), dtype=bool),
            "obs": np.zeros((size, 2), dtype=bool),
        }
        blk.update(oracle.Block.of(entries[first : first + size]).arrays())
        blks.append(blk)
        first += size
    return blks


@pytest.fixture
def fake(monkeypatch, surface_point):
    """
    The surface code's context and real oracle entries, with the block's
    detector values read as bytes (the fake cascade's shot labels).
    """
    _, point, ctx = surface_point
    monkeypatch.setattr(
        decode, "inputs", lambda ctx, blk: (blk["det"], blk["lost"].astype(bool))
    )
    rng = np.random.default_rng(5)
    shots = [point.models(point.sites.draw(rng, 2.0)) for _ in range(23)]
    entries = [oracle.entries(point, s) for s in shots]
    return ctx, entries, _blocks(ctx, entries, (9, 4, 10), rng)


@pytest.mark.parametrize("cuts", [(2,), (1, 2, 3), (3, 6), (6,)])
def test_cut_decode_is_the_whole_decode(fake, cuts):
    ctx, _, blks = fake
    whole = decode.decode_blocks(FakeArm(ctx), blks, None, 5)
    arm = FakeArm(ctx)
    cut = decode.decode_blocks(arm, blks, None, 5, cuts)
    for w, c, blk in zip(whole, cut, blks, strict=True):
        level = blk["det"][:, 0].astype(int)
        assert np.array_equal(w["tier"] == decode.NONE, level >= N_STAGES)
        for key in ("pred", "tier", "iters"):
            assert np.array_equal(w[key], c[key]), key
    # a segment is asked only for the shots the earlier ones did not accept
    level = np.concatenate([blk["det"][:, 0] for blk in blks]).astype(int)
    for lo in (0, *cuts):
        asked = sorted(i for seg, ids in arm.asked if seg[0] == lo for i in ids)
        assert asked == np.flatnonzero(level >= lo).tolist()


def test_each_shot_is_handed_its_own_priors(fake):
    ctx, entries, blks = fake
    m, k = 3.0, 2.0
    priors = oracle.Block.of(entries).priors(ctx, m, k)
    arm = FakeArm(ctx, priors)  # its decode asserts the rows' priors
    decode.decode_blocks(arm, blks, (m, k), 4, (2, 4))
    assert len(arm.asked) > 3


def test_segment_of_cuts_a_gpu_cascade_and_refuses_a_cpu_one():
    config = pytest.importorskip("alg_decoder.config")
    cfgs = [config.named(n) for n in config.names()]
    gpu = [c for c in cfgs if all(s.kind.startswith("gpu_") for s in c.decoder.stages)]
    cpu = [c for c in cfgs if any(s.kind.startswith("cpu_") for s in c.decoder.stages)]
    if not gpu or not cpu:
        pytest.skip("no shipped config of one of the two kinds")
    whole = max(gpu, key=lambda c: len(c.decoder.stages))
    n = len(whole.decoder.stages)
    assert decode.segment_of(whole, 0, None) is whole
    bounds = ((0, 2), (2, n - 1), (n - 1, None))
    parts = [decode.segment_of(whole, lo, hi) for lo, hi in bounds]
    names = [s.name for p in parts for s in p.decoder.stages]
    assert names == [s.name for s in whole.decoder.stages]
    for p in parts:
        assert list(p.execution.stages) == [s.name for s in p.decoder.stages]
        assert p.decoder.blend_alpha == whole.decoder.blend_alpha
    with pytest.raises(ValueError, match="CPU stage"):
        decode.segment_of(cpu[0], 0, 2)


@pytest.mark.parametrize("oracle_arm", [False, True])
def test_a_relay_seed_replaces_every_stage_seed_and_names_its_records(oracle_arm):
    def seeds(cfg):
        return {s.knobs.seed for s in cfg.decoder.stages if hasattr(s.knobs, "seed")}

    base = decode.load_cascade(decode.CONFIG, None, oracle_arm)
    (own,) = seeds(base)  # one seed for every relay of the config
    seeded = decode.load_cascade(decode.CONFIG, None, oracle_arm, relay_seed=7)
    assert seeds(seeded) == {7} and seeded != base
    # the config's own seed is the config: the identity the records check
    same = decode.load_cascade(decode.CONFIG, None, oracle_arm, relay_seed=own)
    assert same == base
    assert decode.cascade_name(decode.CONFIG, None, 7) == f"{decode.CONFIG}_seed7"
    assert decode.cascade_name(decode.CONFIG, None) == decode.CONFIG
