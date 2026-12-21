"""
Residency of the ML decoders: the constructor allocates no device memory, `load`
allocates it, `unload` returns it to the device, both are idempotent, and a decode
after a reload returns the bits of the first.
"""

from __future__ import annotations

import numpy as np
import pytest
from ml_fixtures import MULTI_BLOCK_CODE, body_window, shot_inputs

torch = pytest.importorskip("torch")
from ml_gpu_decoders import gauged_full_shot, gauged_window  # noqa: E402

from ml_decoder.config import RuntimeSettings  # noqa: E402

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device"),
]

EAGER = RuntimeSettings("cuda", True, None)
CUDA_GRAPH = RuntimeSettings("cuda", True, "cuda-graph")
MODES = [
    pytest.param(EAGER, id="eager"),
    pytest.param(CUDA_GRAPH, id="cuda-graph", marks=pytest.mark.slow),
]


def _device_bytes() -> tuple[int, int]:
    torch.cuda.synchronize()
    return torch.cuda.memory_allocated(), torch.cuda.memory_reserved()


def _assert_residency(build, decode) -> None:
    """Hold a decoder to the residency contract of `decoder_eval.protocol`."""
    # cuBLAS takes a workspace of the process on its first matmul and keeps it.
    torch.ones(2, 2, device="cuda") @ torch.ones(2, 2, device="cuda")
    torch.cuda.empty_cache()
    allocated, reserved = _device_bytes()

    decoder = build()
    built = _device_bytes()
    first = decode(decoder)
    loaded = _device_bytes()
    decoder.unload()
    decoder.unload()
    unloaded = _device_bytes()
    decoder.load()
    decoder.load()
    second = decode(decoder)
    decoder.unload()

    assert built[0] == allocated
    assert loaded[0] > allocated
    assert unloaded[0] == allocated
    assert unloaded[1] <= reserved
    for got, want in zip(second[:-1], first[:-1]):
        assert np.array_equal(got, want)


@pytest.mark.parametrize("runtime", MODES)
def test_the_full_shot_decoder_holds_device_memory_only_while_loaded(tmp_path, runtime):
    holder = {}

    def build():
        holder["decoder"], holder["context"] = gauged_full_shot(tmp_path, runtime)
        return holder["decoder"]

    _assert_residency(
        build, lambda decoder: decoder.predict(shot_inputs(holder["context"], 8))
    )


@pytest.mark.parametrize("code", [MULTI_BLOCK_CODE, "gross_144_12_12.npz"])
@pytest.mark.parametrize("runtime", MODES)
def test_the_window_decoder_holds_device_memory_only_while_loaded(
    tmp_path, runtime, code
):
    # gross_144_12_12's body unit has metachecks: its decoder holds the imprint OSD
    _assert_residency(
        lambda: gauged_window(tmp_path, runtime, code),
        lambda decoder: decoder.predict(body_window(decoder, 8)),
    )
