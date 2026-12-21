"""
The released lossy configs, checkpoints and gauge fixings decode fixed inputs to pinned
bits on the CPU, eagerly in float32 (bfloat16 autocast rounds differently across CPUs).

The inputs, `fixtures/shipped_weights_inputs.npz` (16 full shots and 16 first body
windows per basis), are resampled by running this file. Skips without the weights.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
from qec_atom.codes import CSSCode  # noqa: E402
from qec_atom.data import InputData  # noqa: E402
from qec_atom.data.window_data import WindowInputData, WindowKind  # noqa: E402
from qec_atom.experiment import (  # noqa: E402
    AtomicNoiseParams,
    MemoryCircuitParams,
    build_full_shot_context,
    build_window_context,
)
from qec_atom.experiment.full_shot_context import FullShotContext  # noqa: E402
from qec_atom.experiment.window_context import WindowContext  # noqa: E402

from ml_decoder.config import (  # noqa: E402
    FullShotConfig,
    RuntimeSettings,
    WindowConfig,
)
from ml_decoder.full_shot import MLFullShotDecoder  # noqa: E402
from ml_decoder.window import MLWindowDecoder  # noqa: E402

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "src" / "ml_decoder" / "configs"
INPUTS = Path(__file__).resolve().parent / "fixtures" / "shipped_weights_inputs.npz"
CPU_F32 = RuntimeSettings(device="cpu", autocast_bf16=False, compile_mode=None)
ACCEPT_MARGIN = 5.0
N_SHOTS = 16
#: Rounds of a full shot, and of the stream a window context is cut from.
SHOT_ROUNDS, STREAM_ROUNDS = 12, 48
#: Body units a window commits and looks ahead, as the shipped window configs.
COMMIT_UNITS, BUFFER_UNITS = 3, 3
NOISE = AtomicNoiseParams(
    p_reset=2e-3,
    p_meas=2e-3,
    p_data_meas=2e-3,
    p_dep_single=2e-3,
    p_dep_two=2e-3,
    p_dep_idle=2e-4,
    p_loss_single=2e-3,
    p_loss_two=2e-3,
    p_loss_idle=2e-4,
    loss_two_corr=0.5,
)
FIELDS = ("det_values", "det_dirty", "meas_lost")

#: config -> sha256 of the decode's bits
PINS = {
    "attn_lp_gross144_final_v1_lossy_memX_large": (
        "c45cd987b5311974c3d0eb7ae47a27c424b117ce058330f409c98816825f02f3"
    ),
    "attn_lp_gross144_final_v1_lossy_memZ_large": (
        "a2a46b4390fc3ec17d8ebf9a9a9e955e6c49b955118a41669898e8610a948b8a"
    ),
    "window_lp_gross144_final_v1_lossy_memX_large": (
        "b9709b127cda8c47d4e619bb179a6a248727727954e714a40eb512cd4a796e03"
    ),
    "window_lp_gross144_final_v1_lossy_memZ_large": (
        "0fc3b257d2c621faec6bbd835865ba719003df4c40e7c4b8ed3f734826832a43"
    ),
}


@functools.cache
def _contexts(basis: str) -> tuple[FullShotContext, WindowContext]:
    code = CSSCode.load(ROOT / "QEC-Atom" / "data" / "codes" / "gross_144_12_12.npz")
    full = MemoryCircuitParams(basis, SHOT_ROUNDS, "onebit", 4)
    stream = MemoryCircuitParams(basis, STREAM_ROUNDS, "onebit", 4)
    return (
        build_full_shot_context(code, full, NOISE),
        build_window_context(code, stream, NOISE),
    )


def _rooted(path: str | None) -> str | None:
    """Return a config's file below the repository root; skip when it is not there."""
    if path is None:
        return None
    full = ROOT / path
    if not full.is_file():
        pytest.skip(f"{full} is not fetched (README, Install: the checkpoints)")
    return str(full)


def _config(cls: type, name: str) -> FullShotConfig | WindowConfig:
    config = cls.from_json(CONFIGS / f"{name}.json")
    return dataclasses.replace(
        config,
        checkpoint=_rooted(config.checkpoint),
        code_path=str(ROOT / config.code_path),
        readout_gauge_fixing=_rooted(config.readout_gauge_fixing),
        runtime=CPU_F32,
        accept_margin=ACCEPT_MARGIN,
    )


def _arrays(key: str) -> dict[str, np.ndarray]:
    """Unpack the bool arrays of one fixture entry."""
    with np.load(INPUTS) as data:
        return {
            field: np.unpackbits(
                data[f"{key}/{field}"], axis=1, count=int(data[f"{key}/{field}_width"])
            ).astype(bool)
            for field in FIELDS
        }


def _digest(arrays: list[np.ndarray]) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(np.packbits(np.asarray(array, dtype=bool)).tobytes())
    return digest.hexdigest()


def _decode(name: str) -> str:
    basis = name.split("_mem")[1][0]
    full, stream = _contexts(basis)
    if name.startswith("attn_"):
        decoder = MLFullShotDecoder(_config(FullShotConfig, name), full)
        inputs = InputData(**_arrays(f"{basis}/full_shot"), info=[{}] * N_SHOTS)
        obs, accepted, _ = decoder.predict(inputs)
        return _digest([obs, accepted])
    decoder = MLWindowDecoder(_config(WindowConfig, name), stream)
    inputs = WindowInputData(
        **_arrays(f"{basis}/window"),
        info=[{}] * N_SHOTS,
        kind=WindowKind.BODY,
        imprint=None,
    )
    obs, next_imprint, accepted, _ = decoder.predict(inputs)
    return _digest([obs, next_imprint, accepted])


@pytest.mark.parametrize("name", sorted(PINS))
def test_a_shipped_config_decodes_to_its_pinned_bits(name: str) -> None:
    assert _decode(name) == PINS[name], (
        f"{name}: the float32 CPU decode gave other bits than the pinned ones: the "
        "decoder or a file changed, or this CPU's kernels round differently"
    )


def _entry(key: str, data: object) -> dict[str, np.ndarray]:
    entry = {}
    for field in FIELDS:
        array = np.asarray(getattr(data, field), dtype=bool)
        entry[f"{key}/{field}"] = np.packbits(array, axis=1)
        entry[f"{key}/{field}_width"] = np.array(array.shape[1])
    return entry


def _sample() -> None:
    """Sample the fixture's inputs and write them."""
    from qec_atom.simulation import StreamTableauSampler, TableauSampler

    entries = {}
    for seed, basis in enumerate("XZ"):
        full, stream = _contexts(basis)
        shots = TableauSampler(
            full.circuit, zero_meas_lost=True, seed=2 * seed, convention="raw"
        ).sample_batch(N_SHOTS)
        entries.update(_entry(f"{basis}/full_shot", shots))
        sampler = StreamTableauSampler(
            stream, COMMIT_UNITS, BUFFER_UNITS, N_SHOTS, seed=2 * seed + 1
        )
        window = next(
            item.inputs for item in sampler if item.inputs.kind is WindowKind.BODY
        )
        entries.update(_entry(f"{basis}/window", window))
    INPUTS.parent.mkdir(exist_ok=True)
    np.savez_compressed(INPUTS, **entries)


if __name__ == "__main__":
    _sample()
