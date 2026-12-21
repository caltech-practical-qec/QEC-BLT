"""The cascade's lossless variant (`scripts.shot_weight.decode`)."""

from __future__ import annotations

import pytest

pytest.importorskip("numba")

from scripts.shot_weight import decode


def test_lossless_cascade_keeps_the_stages() -> None:
    config = pytest.importorskip("alg_decoder.config")
    cfg = config.named(decode.CONFIG)
    free = decode.lossless(cfg)
    assert [s.name for s in free.decoder.stages] == decode.stage_names()
    assert len(decode.stage_labels()) == len(decode.stage_names())
    assert free.decoder.blend_alpha == 0.0
    assert all(
        getattr(s.knobs, "soft_merge", None) is None for s in free.decoder.stages
    )
    assert free.execution == cfg.execution
    assert cfg.decoder.blend_alpha == 1.0  # the input is untouched


class _Short(Exception):
    """Stands in for the card's error."""


def test_a_shard_is_decoded_at_the_batch_that_fits(monkeypatch) -> None:
    # a cascade whose decode runs out of memory above 500 shots a call
    asked: list[int] = []

    class Fake(decode.Cascade):
        def __init__(self) -> None:
            self._build = lambda: object()
            self._decoder = self._build()

        def unload(self) -> None:
            self._decoder = None

        def decode(self, shard, batch=2000, log=None):
            asked.append(batch)
            if batch > 500:
                raise _Short("cudaErrorMemoryAllocation: out of memory")
            from types import SimpleNamespace

            return SimpleNamespace(meta={})

    rec = Fake().decode_within_memory(None, batch=2000)
    assert asked == [2000, 1000, 500] and rec.meta["batch"] == 500
    # another error is not swallowed, and the halving stops at 125 shots
    assert decode.out_of_memory(_Short("CUDA out of memory"))
    assert not decode.out_of_memory(ValueError("a wrong shape"))

    class Never(Fake):
        def decode(self, shard, batch=2000, log=None):
            asked.append(batch)
            raise _Short("out of memory")

    asked.clear()
    with pytest.raises(_Short):
        Never().decode_within_memory(None, batch=500)
    assert asked == [500, 250, 125]
