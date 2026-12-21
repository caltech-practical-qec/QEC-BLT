"""
Helpers of the ML decoder tests: QEC-Atom codes, contexts and tiny checkpoints.

Code files come from the installed QEC-Atom checkout (`<checkout>/data/codes`); a test
skips when the file is absent. `MULTI_BLOCK_CODE` is built per session instead. Models
are tiny, randomly initialized, and saved as training checkpoints
(`{"model_state_dict": ...}`), so the decoders load them as they load trained ones.
"""

from __future__ import annotations

import atexit
import dataclasses
import functools
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("qec_atom")

import torch  # noqa: E402
from qec_atom.codes import CSSCode  # noqa: E402
from qec_atom.codes.group_algebra import (  # noqa: E402
    GROUP_DUMP_DIR,
    ORDERING_SORTED,
    GroupAlgebra,
    group_dump_name,
)
from qec_atom.codes.lifted_product import LiftedProductCode  # noqa: E402
from qec_atom.data import InputData  # noqa: E402
from qec_atom.data.window_data import WindowInputData, WindowKind  # noqa: E402
from qec_atom.experiment import (  # noqa: E402
    AtomicNoiseParams,
    FullShotContext,
    MemoryCircuitParams,
    build_full_shot_context,
    memory_unit_spec,
)
from qec_atom.experiment.window_context import WindowContext  # noqa: E402

from ml_decoder.config import (  # noqa: E402
    FullShotConfig,
    JointWindowConfig,
    ModelSettings,
    RuntimeSettings,
    WindowConfig,
)
from ml_decoder.gauge_fixing import ReadoutGaugeFixing  # noqa: E402
from ml_decoder.models.common.irreps import group_dump_dir, load_irreps  # noqa: E402
from ml_decoder.models.common.lp_structure.code_layout import (  # noqa: E402
    LPCodeView,
    load_lp_arrays,
)
from ml_decoder.models.common.lp_structure.memory_layout import (  # noqa: E402
    MemoryLayout,
)

#: Pauli and loss noise, so every error mechanism and loss column of the circuit exists.
NOISE = AtomicNoiseParams(
    p_reset=1e-3,
    p_meas=1e-3,
    p_dep_single=1e-3,
    p_dep_two=1e-3,
    p_dep_idle=1e-3,
    p_loss_single=1e-3,
    p_loss_two=1e-3,
)
PAULI_NOISE = dataclasses.replace(NOISE, p_loss_single=0.0, p_loss_two=0.0)
#: The noise levels the window rollouts were sampled at; a window context is cut from
#: a noisy template, and its body block does not depend on the rates.
DEP_3E_3 = AtomicNoiseParams(
    p_reset=3e-3,
    p_meas=3e-3,
    p_data_meas=3e-3,
    p_dep_single=3e-3,
    p_dep_two=3e-3,
    p_dep_idle=3e-4,
)
DEP_1E_3_LOSS_1E_3 = AtomicNoiseParams(
    p_reset=1e-3,
    p_meas=1e-3,
    p_data_meas=1e-3,
    p_dep_single=1e-3,
    p_dep_two=1e-3,
    p_dep_idle=1e-4,
    p_loss_single=1e-3,
    p_loss_two=1e-3,
    p_loss_idle=1e-4,
    loss_two_corr=0.5,
)
TINY = ModelSettings(
    embed_dim=32,
    num_heads=2,
    num_layers=1,
    hidden_factor=2.0,
    activation="SwiGLU",
    gated_attn=True,
    head_dim=None,
)
CPU = RuntimeSettings(device="cpu", autocast_bf16=False, compile_mode=None)
#: The tests' small second code, of several blocks, which no QEC-Atom checkout ships:
#: `code_path` returns `multi_block_code()` for this name.
MULTI_BLOCK_CODE = "multi_block_lp_360_72.npz"
#: The group of `gross_144_12_12`, whose group dump in the sorted ordering, in
#: QEC-Atom's `data/groups/`, holds the irreps of `MULTI_BLOCK_CODE`.
MULTI_BLOCK_GROUP = "DirectProduct(CyclicGroup(12), CyclicGroup(6))"
#: The terms (element positions in the sorted ordering) of the one entry of
#: `gross_144_12_12`'s stored base matrices `lp_h_a` and `lp_h_b`.
GROSS_A_TERMS = (4, 5, 6)
GROSS_B_TERMS = (1, 2, 16)


@functools.cache
def multi_block_code() -> Path:
    """
    Build and save the [[360, 72]] lifted product LP(A, B) over `MULTI_BLOCK_GROUP`.

    A = [1, a] and B = [1, b], with a and b of `GROSS_A_TERMS` and `GROSS_B_TERMS`,
    in the sorted ordering (the shipped group dump's Cayley table). The identity
    entries give both check matrices full rank, so the body unit has no metachecks
    and the window decoders build no imprint OSD. The code is saved once per session
    to a temporary directory laid out as QEC-Atom's `data/` (`codes/`, `groups/`).
    """
    group = GroupAlgebra.from_expression(MULTI_BLOCK_GROUP)
    one = [group.identity_index]
    code = LiftedProductCode.from_base_matrices(
        group,
        [[one, list(GROSS_A_TERMS)]],
        [[one, list(GROSS_B_TERMS)]],
        name=Path(MULTI_BLOCK_CODE).stem,
    )
    directory = Path(tempfile.mkdtemp(prefix="ml_decoder_codes_"))
    atexit.register(shutil.rmtree, directory, ignore_errors=True)
    path = code.save(directory / "codes" / MULTI_BLOCK_CODE)
    dump = group_dump_name(MULTI_BLOCK_GROUP, ORDERING_SORTED)
    group_dir = group_dump_dir(path)
    group_dir.mkdir()
    shutil.copyfile(GROUP_DUMP_DIR / dump, group_dir / dump)
    return path


def code_path(name: str) -> Path:
    """
    Return a QEC-Atom code file, skipping the test when the checkout has none;
    `MULTI_BLOCK_CODE` is built (`multi_block_code`).
    """
    import qec_atom

    if name == MULTI_BLOCK_CODE:
        return multi_block_code()
    path = Path(qec_atom.__file__).resolve().parents[2] / "data" / "codes" / name
    if not path.is_file():
        pytest.skip(f"the QEC-Atom checkout has no {path}")
    return path


def full_shot_context(
    code: CSSCode,
    basis: str,
    rounds: int,
    tele_period: int | None,
    gadget: str = "knill",
) -> FullShotContext:
    """
    Build a noisy memory context: standard without a period, else a teleportation
    memory of `gadget` ("knill" or "onebit").

    A standard memory never reloads atoms, so it gets `PAULI_NOISE` (no loss).
    """
    circuit_type = "standard" if tele_period is None else gadget
    params = MemoryCircuitParams(basis, rounds, circuit_type, tele_period)
    noise = NOISE if tele_period is not None else PAULI_NOISE
    return build_full_shot_context(code, params, noise)


def window_context(full: FullShotContext, num_rounds: int) -> WindowContext:
    """Cut a template context into units at the builder's unit spec."""
    unit_rounds, unit_offset = memory_unit_spec(full.params)
    return WindowContext.build(
        full, num_rounds=num_rounds, unit_rounds=unit_rounds, unit_offset=unit_offset
    )


def save_checkpoint(
    model: torch.nn.Module, path: Path, fix_readout_gauge: bool | None = None
) -> Path:
    """
    Save `model` in the training checkpoint format; `fix_readout_gauge`, when given,
    is recorded under that key, and otherwise the key is absent.
    """
    payload: dict[str, object] = {"model_state_dict": model.state_dict()}
    if fix_readout_gauge is not None:
        payload["fix_readout_gauge"] = fix_readout_gauge
    torch.save(payload, path)
    return path


def save_fixing(path: Path, arrays: dict[str, object]) -> Path:
    """Write a readout gauge fixing file as `scripts/export_readout_gauge.py` does."""
    np.savez(path, **{k: np.asarray(v) for k, v in arrays.items()})
    return path


def random_fixing(
    path: Path, kind: str, num_detectors: int, num_measurements: int, span: int
) -> Path:
    """
    Write a fixing of random directions in one level: every detector the pivot of
    one, each with three other detectors up to `span` units on. The decoders only
    apply a fixing, so it need not be one a circuit derives.
    """
    rng = np.random.default_rng(0)
    count = 3 * num_detectors
    return save_fixing(
        path,
        {
            "kind": kind,
            "num_detectors": num_detectors,
            "num_measurements": num_measurements,
            "span": span,
            "measurement": np.arange(num_detectors) % num_measurements,
            "pivot": np.arange(num_detectors),
            "other_indptr": np.arange(0, count + 1, 3),
            "other_unit": rng.integers(0, span + 1, count),
            "other_flat": rng.integers(0, num_detectors, count),
            "level_indptr": [0, num_detectors],
            "det_baseline": np.zeros(num_detectors, dtype=bool),
        },
    )


def multi_level_fixing(
    path: Path, rng: np.random.Generator, span: int, kind: str = "window"
) -> ReadoutGaugeFixing:
    """
    Load a fixing of three levels of distinct pivots. A direction may flip pivots of
    other levels of its own unit but none of its own level, may name a target twice
    (so XOR and OR differ) and shares targets and measurements with other directions.
    """
    n_det, n_meas, n_levels = 10, 4, 3
    pivots = rng.permutation(n_det)[: 2 * n_levels].reshape(n_levels, 2)
    rows, levels = [], [0]
    for level in range(n_levels):
        others = np.setdiff1d(np.arange(n_det), pivots[level])
        for pivot in pivots[level]:
            flat = rng.choice(others, size=4)
            unit = rng.integers(0, span + 1, size=4)
            unit[rng.integers(0, 4)] = 0
            flat[-1], unit[-1] = flat[0], unit[0]
            rows.append((pivot, rng.integers(0, n_meas), unit, flat))
        levels.append(len(rows))
    arrays = {
        "kind": kind,
        "num_detectors": n_det,
        "num_measurements": n_meas,
        "span": span,
        "measurement": [row[1] for row in rows],
        "pivot": [row[0] for row in rows],
        "other_indptr": np.arange(0, 4 * len(rows) + 1, 4),
        "other_unit": np.concatenate([row[2] for row in rows]),
        "other_flat": np.concatenate([row[3] for row in rows]),
        "level_indptr": levels,
        "det_baseline": rng.random(n_det) < 0.5,
    }
    return ReadoutGaugeFixing.load(save_fixing(path, arrays))


def walk_fixing(
    fixing: ReadoutGaugeFixing,
    det_values: np.ndarray,
    meas_lost: np.ndarray,
    commit_units: int,
    raw: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Gauge-fix a batch by definition, the reference for `DeviceGaugeFixing`.

    Unit by unit and level by level, every direction of a lost measurement whose
    pivot has fired clears the pivot and flips its other detectors.

    Returns:
        The gauge-fixed detector values, in the convention of `det_values`, and the
        crossing: what the directions of the commit region put on the `span` units
        after it, a write past the window included.

    """
    n_det, n_meas = fixing.num_detectors, fixing.num_measurements
    units = det_values.shape[1] // n_det
    baseline = np.tile(fixing.det_baseline, units) & raw
    fired = np.zeros(
        (det_values.shape[0], max(units, commit_units + fixing.span) * n_det), bool
    )
    fired[:, : units * n_det] = det_values ^ baseline
    region = slice(commit_units * n_det, (commit_units + fixing.span) * n_det)
    before = fired[:, region].copy()
    crossing = np.zeros_like(before)
    levels = list(zip(fixing.level_indptr[:-1], fixing.level_indptr[1:]))
    for unit in range(units):
        for lo, hi in levels:
            active = [
                meas_lost[:, unit * n_meas + fixing.measurement[d]]
                & fired[:, unit * n_det + fixing.pivot[d]]
                for d in range(lo, hi)
            ]
            for d, applies in zip(range(lo, hi), active):
                fired[:, unit * n_det + fixing.pivot[d]] ^= applies
                for e in range(fixing.other_indptr[d], fixing.other_indptr[d + 1]):
                    cell = (unit + fixing.other_unit[e]) * n_det + fixing.other_flat[e]
                    if cell < fired.shape[1]:
                        fired[:, cell] ^= applies
        if unit == commit_units - 1:
            crossing = fired[:, region] ^ before
    return fired[:, : units * n_det] ^ baseline, crossing


def full_shot_config(code: Path, checkpoint: Path) -> FullShotConfig:
    """A lossy full-shot config of the tiny model on the CPU."""
    return FullShotConfig(
        checkpoint=str(checkpoint),
        code_path=str(code),
        model=TINY,
        lossless=False,
        readout_gauge_fixing=None,
        runtime=CPU,
        accept_margin=None,
    )


def window_config(code: Path, checkpoint: Path, **changes: object) -> WindowConfig:
    """A lossy 1+1-unit window config of the tiny models on the CPU."""
    config = WindowConfig(
        checkpoint=str(checkpoint),
        code_path=str(code),
        imprint_model=TINY,
        obs_model=TINY,
        commit_units=1,
        buffer_units=1,
        window_span=1,
        lossless=False,
        imprint_osd=True,
        osd_order=2,
        readout_gauge_fixing=None,
        runtime=CPU,
        accept_margin=None,
    )
    return dataclasses.replace(config, **changes)


def joint_window_config(
    code: Path, checkpoint: Path, **changes: object
) -> JointWindowConfig:
    """`window_config` with one tiny joint model in place of the two models."""
    base = window_config(code, checkpoint)
    shared = {
        field.name: getattr(base, field.name)
        for field in dataclasses.fields(base)
        if field.name not in ("imprint_model", "obs_model")
    }
    return dataclasses.replace(JointWindowConfig(joint_model=TINY, **shared), **changes)


def full_shot_model(
    code_file: Path, context: FullShotContext, settings: ModelSettings = TINY
) -> torch.nn.Module:
    """Build the lossy attention decoder of `context`, seeded, unloaded."""
    from ml_decoder.models.attn_lp_decoder.decoder import AttnLPDecoder
    from ml_decoder.models.common.tokenizer import LPTokenizer

    view = _view(code_file, context)
    tokenizer = LPTokenizer(view, context, lossless=False)
    irreps = load_irreps(view.cayley_table, group_dump_dir(code_file))
    torch.manual_seed(0)
    return AttnLPDecoder(settings, tokenizer.tokens, tokenizer.feat_dim, irreps)


def full_shot_checkpoint(
    code_file: Path,
    context: FullShotContext,
    directory: Path,
    fix_readout_gauge: bool | None = None,
    settings: ModelSettings = TINY,
) -> Path:
    """Build the tiny lossy attention decoder of `context` and save its checkpoint."""
    model = full_shot_model(code_file, context, settings)
    return save_checkpoint(
        model, directory / f"full_shot_{fix_readout_gauge}.pt", fix_readout_gauge
    )


def window_model(
    config: WindowConfig | JointWindowConfig, context: WindowContext
) -> torch.nn.Module:
    """Build the window decoder of `config` on `context`, seeded, unloaded."""
    from ml_decoder.models.common.window.tokenizer import WindowLPTokenizer
    from ml_decoder.models.window_lp_decoder.decoder import WindowLPDecoder
    from ml_decoder.models.window_lp_decoder.joint import JointWindowLPDecoder

    view = _view(Path(config.code_path), context)
    tokenizer = WindowLPTokenizer(
        view,
        context,
        config.commit_units,
        config.buffer_units,
        config.window_span,
        config.lossless,
    )
    irreps = load_irreps(view.cayley_table, group_dump_dir(config.code_path))
    torch.manual_seed(0)
    if isinstance(config, JointWindowConfig):
        return JointWindowLPDecoder(tokenizer, config.joint_model, irreps)
    return WindowLPDecoder(tokenizer, config.imprint_model, config.obs_model, irreps)


def window_checkpoint(
    config: WindowConfig | JointWindowConfig,
    context: WindowContext,
    directory: Path,
    fix_readout_gauge: bool | None = None,
) -> Path:
    """Build the window decoder of `config` on `context` and save its checkpoint."""
    return save_checkpoint(
        window_model(config, context),
        directory / f"window_{fix_readout_gauge}.pt",
        fix_readout_gauge,
    )


def _view(code_file: Path, context: FullShotContext | WindowContext) -> LPCodeView:
    """Return the code view of a context, as the decoders build it."""
    lp = load_lp_arrays(code_file, context.code)
    return LPCodeView.from_code(context.code, lp, MemoryLayout.from_context(context))


def shot_inputs(context: FullShotContext, n_shots: int, seed: int = 0) -> InputData:
    """Random lossy shots of a full-shot context."""
    rng = np.random.default_rng(seed)
    n_det, n_meas = context.circuit.num_detectors, context.circuit.num_measurements
    return InputData(
        meas_lost=rng.random((n_shots, n_meas)) < 0.01,
        det_values=rng.random((n_shots, n_det)) < 0.05,
        det_dirty=rng.random((n_shots, n_det)) < 0.01,
        info=[{}] * n_shots,
    )


def body_window(
    decoder: object,
    n_shots: int,
    seed: int = 0,
    imprint: bool = True,
    kind: WindowKind = WindowKind.BODY,
) -> WindowInputData:
    """Random lossy windows of the layout of an `MLWindowDecoder`."""
    tokenizer = decoder._tokenizer  # type: ignore[attr-defined]
    rng = np.random.default_rng(seed)
    width = tokenizer.window_units * tokenizer.num_det_unit
    n_meas = tokenizer.window_units * tokenizer._unit_meas.num_meas_unit
    return WindowInputData(
        meas_lost=rng.random((n_shots, n_meas)) < 0.01,
        det_values=rng.random((n_shots, width)) < 0.05,
        det_dirty=rng.random((n_shots, width)) < 0.01,
        info=[{}] * n_shots,
        kind=kind,
        imprint=rng.random((n_shots, tokenizer.imprint_width)) < 0.05
        if imprint
        else None,
    )
