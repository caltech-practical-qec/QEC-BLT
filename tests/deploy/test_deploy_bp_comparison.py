"""
`job=bp_comparison` (`deploy/bp_comparison.py`): circuits, noise, file names, relay
configurations, correlation patches, the counting of `decode_basis` on the tiny
lossy Steane memory (with stand-ins, and on a GPU with the real decoders), the JSON
and per-shot outputs, the local launch, the Modal plan and `modal_app.submit`.
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from deploy_conf import composed
from omegaconf import DictConfig, OmegaConf

from deploy import bp_comparison, build
from deploy import main as deploy_main

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "decoder_eval"))

import eval_datasets  # noqa: E402

GIT = {"repository": "a" * 40, "repository_dirty": False, "qec_atom": "b" * 40}


def _job(**overrides: object) -> DictConfig:
    args = [f"job.{k}={v}" for k, v in overrides.items()]
    return composed(["job=bp_comparison", *args]).job


def test_the_loss_rate_is_every_gates_and_a_tenth_at_idle() -> None:
    # the paper's model: each gate channel at the full rate
    assert bp_comparison.loss_rates(0.00125) == {
        "p_loss_single": 0.00125,
        "p_loss_two": 0.00125,
        "p_loss_idle": 0.000125,
    }


@pytest.mark.parametrize(
    "circuit, circuit_type, tele_period",
    [("knill4", "knill", 4), ("onebit4", "onebit", 4), ("memory", "standard", None)],
)
def test_each_circuit_is_qec_atoms_memory_of_its_gadget(
    circuit: str, circuit_type: str, tele_period: int | None
) -> None:
    # Arrange
    data = bp_comparison.data_config(_job(circuit=circuit, dep=0.002, loss=0.002), "Z")
    # Act
    context = build.context(data)
    # Assert
    assert context.params.circuit_type == circuit_type
    assert context.params.tele_period == tele_period
    assert context.params.num_rounds == bp_comparison.ROUNDS
    assert data.noise.p_dep_idle == pytest.approx(0.0002)
    assert data.noise.p_loss_two == data.noise.p_loss_single == 0.002
    assert data.noise.p_loss_idle == pytest.approx(0.0002)


def test_an_unknown_circuit_is_refused() -> None:
    with pytest.raises(ValueError, match="job.circuit"):
        bp_comparison.data_config(_job(circuit="knill2"), "Z")


def test_the_dem_tag_names_each_loss_channels_rate() -> None:
    job = _job(
        circuit="memory", dep=0.00125, loss=0.00125, shots=250000,
        correlation_patches=False,
    )  # fmt: skip
    assert bp_comparison.dem_tag(job, "X") == (
        "gross144_x_r12_standard_dep0.00125_ls0.00125_l20.00125_c0.5_li0.000125"
    )
    assert bp_comparison.file_name(job) == (
        "memory_dep0.00125_loss0.00125_150iters_bp_250000shots.json"
    )
    every = _job(
        circuit="onebit4", variants="[loss,ladder,lossless]", correlation_patches=False
    )
    assert bp_comparison.file_name(every).endswith(
        "_bp_loss+ladder+lossless_2000shots.json"
    )


def test_the_correlation_patches_and_a_tag_are_named_in_the_file() -> None:
    job = _job(circuit="onebit4", layers="colored", variants="[ladder]")
    assert job.correlation_patches  # on by default
    assert bp_comparison.file_name(job) == (
        "onebit4_dep0.00125_loss0.00125_150iters_bp_colored_ladder_patches"
        "_2000shots.json"
    )
    tagged = _job(circuit="onebit4", tag="seed2")
    assert bp_comparison.file_name(tagged) == (
        "onebit4_dep0.00125_loss0.00125_150iters_bp_patches_seed2_2000shots.json"
    )


def test_a_relay_run_is_named_relay() -> None:
    job = _job(
        decoder="relay", iters=500, layers="colored",
        variants="[loss,ladder,lossless]",
    )  # fmt: skip
    assert bp_comparison.file_name(job) == (
        "onebit4_dep0.00125_loss0.00125_500iters_relay_colored_loss+ladder+lossless"
        "_patches_2000shots.json"
    )


def test_an_unknown_decoder_is_refused() -> None:
    with pytest.raises(ValueError, match="job.decoder"):
        bp_comparison.file_name(_job(decoder="osd"))


@pytest.mark.parametrize(
    "layers, tag",
    [
        ("flooding", "_flooding"),
        (1, "_flooding"),  # one layer is flooding
        ("serial", "_serial"),
        ("colored", "_colored"),
        ("colored24", "_colored"),  # the 24-layer cut keeps its name
        ("colored216", "_colored216"),
        (64, "_layers64"),
        (224, ""),  # the default schedule adds no tag
    ],
)
def test_a_schedule_other_than_224_layers_is_named_in_the_file(
    layers: object, tag: str
) -> None:
    job = _job(
        circuit="onebit4", layers=layers, variants="[loss,ladder,lossless]",
        correlation_patches=False,
    )  # fmt: skip
    assert bp_comparison.file_name(job) == (
        f"onebit4_dep0.00125_loss0.00125_150iters_bp{tag}"
        "_loss+ladder+lossless_2000shots.json"
    )


@pytest.mark.parametrize(
    "layers, n_checks, expected",
    [
        ("flooding", 1728, 1),
        (1, 1728, 1),
        ("serial", 1728, 1728),
        ("colored", 1728, 24),
        ("colored216", 1728, 216),
        (224, 1728, 224),
    ],
)
def test_the_schedule_gives_the_layers_on_a_dem(
    layers: object, n_checks: int, expected: int
) -> None:
    assert bp_comparison.layers_of(_job(layers=layers), n_checks) == expected


@pytest.mark.parametrize(
    "layers, expected",
    [("colored", -2), ("colored216", -2), ("flooding", 0), ("serial", 0), (224, 0)],
)
def test_only_the_colored_schedule_cuts_its_layers_by_a_coloring(
    layers: object, expected: int
) -> None:
    from alg_decoder.gpu.kernels.common import COLORED

    assert COLORED == -2  # the coloring of seed 0, the 24-layer cascade's relays'
    assert bp_comparison.check_order_of(_job(layers=layers)) == expected


@pytest.mark.parametrize("layers", ["flood", 0, -3, "true", "colored1", "coloredx"])
def test_an_unknown_schedule_is_refused(layers: object) -> None:
    with pytest.raises(ValueError, match="job.layers"):
        bp_comparison.file_name(_job(layers=layers))


def test_an_unknown_variant_is_refused() -> None:
    with pytest.raises(ValueError, match="job.variants"):
        bp_comparison.file_name(_job(variants="[loss,relay]"))


def test_the_checkpoints_are_every_check_every_iterations() -> None:
    assert bp_comparison.checkpoints(_job(iters=20)) == [5, 10, 15, 20]


def _relay_job(**overrides: object) -> DictConfig:
    """A relay job of 500 iterations, every variant, `relay` set to `configs`."""
    configs = overrides.pop("configs", None)
    settings: dict[str, object] = {
        "decoder": "relay", "iters": 500, "layers": "colored",
        "variants": "[loss,ladder,lossless]",
    }  # fmt: skip
    job = _job(**{**settings, **overrides})
    if configs is not None:
        job.relay = configs
    return job


IBM = {
    "name": "ibm", "gamma0": 0.125, "gamma0_iters": 80, "gamma_center": 0.21,
    "gamma_width": 0.9, "leg_max_iter": 20, "quorum": 1,
}  # fmt: skip


def test_the_default_relay_is_the_tuned_relays_pass() -> None:
    ((tuned, variants),) = bp_comparison.relay_settings(_relay_job())
    assert dataclasses.asdict(tuned) == {
        "name": "tuned", "gamma0": 0.1, "gamma0_iters": 80, "gamma_center": 0.25,
        "gamma_width": 0.8, "leg_max_iter": 20, "quorum": 3,
    }  # fmt: skip
    assert variants == ["loss", "ladder", "lossless"]
    assert tuned.legs(500) == 21
    assert tuned.checkpoints(500) == [80 + 20 * k for k in range(22)]


def test_a_relay_configuration_may_run_some_variants_only() -> None:
    job = _relay_job(configs=[IBM, {**IBM, "name": "lad", "variants": ["ladder"]}])
    (ibm, every), (lad, ladder) = bp_comparison.relay_settings(job)
    assert (ibm.name, every) == ("ibm", ["loss", "ladder", "lossless"])
    assert (lad.name, ladder) == ("lad", ["ladder"])


@pytest.mark.parametrize(
    "configs, match",
    [
        ([{**IBM, "leg_max_iter": 25}], "whole legs"),  # 420 is not legs of 25
        ([{**IBM, "gamma0_iters": 500}], "whole legs"),  # no later leg
        ([{**IBM, "quorum": 0}], ">= 1"),
        ([{**IBM, "alpha": 0.8}], "unknown keys"),
        ([IBM, IBM], "unique names"),
        ([], "one or more"),
        ([{**IBM, "variants": ["relay"]}], "not all in"),
    ],
)
def test_a_relay_configuration_that_cannot_run_is_refused(
    configs: list[dict[str, Any]], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        bp_comparison.relay_settings(_relay_job(configs=configs))


def test_the_correlation_patches_go_on_the_ladder_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """
    Ladder BP's graph has the patches; loss and lossless BP run no ladder, so
    theirs never do.
    """
    pair_loss = dataclasses.replace(eval_datasets.LOSSY, loss_two_corr=0.5)
    context = build.context(_steane(monkeypatch, tmp_path, pair_loss, rounds=6))
    for blend, patched in [(0.0, False), (1.0, True)]:
        on = build.comparison_graph(context, blend=blend, correlation_patches=True)
        off = build.comparison_graph(context, blend=blend, correlation_patches=False)
        assert (on.corr is not None) == patched, blend
        assert off.corr is None


def test_loss_bp_decodes_the_linear_dem_with_pair_loss_merged_in(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """
    Loss BP's graph is the linear DEM: no wire, no patch, static loss priors.

    With pair loss its priors differ from the ladder DEM's; above blend 0 the
    linear model is refused, having no ladder.
    """
    from alg_decoder.dem_tools.map_to_context import map_to_context
    from alg_decoder.problem import dem_map

    pair_loss = dataclasses.replace(eval_datasets.LOSSY, loss_two_corr=0.5)
    context = build.context(_steane(monkeypatch, tmp_path, pair_loss, rounds=6))
    linear = build.comparison_graph(
        context, blend=0.0, correlation_patches=True, model="linear"
    )
    assert linear.num_wires == 0 and linear.corr is None
    expected = map_to_context(dem_map(context.circuit), context.circuit, model="linear")
    assert np.array_equal(np.asarray(linear.cond_llr), np.asarray(expected.cond_llr))
    ladder = build.comparison_dem(context, "ladder")
    assert not np.array_equal(
        np.sort(np.asarray(expected.cond_llr)), np.sort(np.asarray(ladder.cond_llr))
    )
    assert build.comparison_dem(context, "linear") is build.comparison_dem(
        context, "linear"
    )
    with pytest.raises(ValueError, match="no ladder"):
        build.comparison_graph(
            context, blend=1.0, correlation_patches=False, model="linear"
        )


class _AcceptAllZero:
    """
    BP stand-in: every shot converges at every checkpoint, to `width` all-zero
    observables; records its knobs and whether it saw any loss flag.
    """

    built: list[_AcceptAllZero] = []
    width = 0

    def __init__(self, context: object, **knobs: Any) -> None:
        self.knobs, self.saw_loss, self.closed = knobs, False, False
        _AcceptAllZero.built.append(self)

    def run(self, det_values: np.ndarray, meas_lost: np.ndarray) -> list[dict]:
        self.saw_loss |= bool(meas_lost.any())
        n = len(det_values)
        iters, every = self.knobs["iters"], self.knobs["check_every"]
        out = []
        for it in range(every, iters + 1, every):
            point: dict[str, Any] = {"iters": it}
            for mode in bp_comparison.MODES:
                point[f"{mode}_converged"] = np.ones(n, dtype=bool)
                point[f"{mode}_obs"] = np.zeros((n, self.width), dtype=bool)
            out.append(point)
        return out

    def close(self) -> None:
        self.closed = True


#: the GPU test's noise: loss low enough that BP converges most shots
MILD_LOSS = dataclasses.replace(
    eval_datasets.LOSSY, p_loss_idle=2e-4, p_loss_single=1e-3, p_loss_two=2e-3
)


def _steane(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    noise: object = eval_datasets.LOSSY,
    rounds: int = eval_datasets.ROUNDS,
) -> DictConfig:
    """Make `data_config` give the tiny lossy Steane memory, full shots."""
    from qec_atom.codes import steane

    code = tmp_path / "steane.npz"
    steane().save(code)
    params = dataclasses.asdict(eval_datasets.params(rounds))
    params.pop("native_basis")
    data = OmegaConf.create(
        {
            "code": str(code),
            "shape": build.FULL_SHOT,
            "params": params,
            "noise": dataclasses.asdict(noise),  # type: ignore[call-overload]
        }
    )
    monkeypatch.setattr(bp_comparison, "data_config", lambda job, basis: data)
    return data


def test_decode_basis_counts_each_variant_at_each_checkpoint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Arrange
    data = _steane(monkeypatch, tmp_path)
    n_obs = build.context(data).circuit.num_observables
    _AcceptAllZero.built = []
    monkeypatch.setattr(_AcceptAllZero, "width", n_obs)
    monkeypatch.setattr(build, "CheckpointBP", _AcceptAllZero)
    job = _job(shots=64, iters=10, variants="[loss,lossless]")
    # Act
    out = bp_comparison.decode_basis(job, "Z", tmp_path / "shots")
    # Assert
    from decoder_eval.data import open_shots, shot_targets

    shots_dir = next((tmp_path / "shots").iterdir())
    dataset = open_shots(shots_dir, build.context(data))
    zero = int((~shot_targets(dataset, range(len(dataset))).any(axis=1)).sum())
    dataset.close()
    assert set(out["bp"]) == {"loss", "lossless"}
    for counts in out["bp"].values():
        for mode in bp_comparison.MODES:
            assert counts[mode]["correct"] == [zero, zero]
            assert counts[mode]["wrong"] == [32 - zero, 32 - zero]
    loss, lossless = _AcceptAllZero.built
    assert loss.saw_loss and not lossless.saw_loss
    assert loss.knobs["blend"] == 0.0 and lossless.knobs["blend"] == 0.0
    assert loss.knobs["correlation_patches"] and lossless.knobs["correlation_patches"]
    # loss BP on the linear DEM, lossless BP on the ladder DEM
    assert loss.knobs["graph"].num_wires == 0 < lossless.knobs["graph"].num_wires
    assert loss.knobs["layers"] == lossless.knobs["layers"] == 224 == out["layers"]
    assert loss.knobs["check_order"] == lossless.knobs["check_order"] == 0
    assert loss.closed and lossless.closed


@pytest.mark.parametrize("layers", ["flooding", "serial", "colored"])
def test_decode_basis_runs_bp_on_the_schedules_layers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, layers: str
) -> None:
    # Arrange
    data = _steane(monkeypatch, tmp_path)
    n_checks = build.context(data).circuit.num_detectors
    _AcceptAllZero.built = []
    monkeypatch.setattr(
        _AcceptAllZero, "width", build.context(data).circuit.num_observables
    )
    monkeypatch.setattr(build, "CheckpointBP", _AcceptAllZero)
    job = _job(shots=8, iters=10, layers=layers, variants="[ladder]")
    # Act
    out = bp_comparison.decode_basis(job, "Z", tmp_path / "shots")
    # Assert
    expected = {"flooding": 1, "serial": n_checks, "colored": 24}[layers]
    (ladder,) = _AcceptAllZero.built
    assert ladder.knobs["layers"] == expected == out["layers"]
    assert ladder.knobs["check_order"] == (-2 if layers == "colored" else 0)


class _RelayStandIn:
    """
    Relay stand-in: shot i of a call first converges at the end of leg `i %
    (legs + 1)` (the last value: never), weight 2, to `width` all-zero
    observables; with a quorum above 1 also at the next leg, if any, lighter
    (weight 1) and to all-one observables. Records its knobs and whether it saw
    any loss flag.
    """

    built: list[_RelayStandIn] = []
    width = 0

    def __init__(self, context: object, **knobs: Any) -> None:
        self.knobs, self.saw_loss, self.closed = knobs, False, False
        self.ends = knobs["settings"].checkpoints(knobs["iters"])
        _RelayStandIn.built.append(self)

    def run(self, det_values: np.ndarray, meas_lost: np.ndarray) -> dict[str, Any]:
        self.saw_loss |= bool(meas_lost.any())
        n, q = len(det_values), int(self.knobs["settings"].quorum)
        legs = np.arange(n) % (len(self.ends) + 1)
        ends = np.array([*self.ends, -1, -1], dtype=np.int32)
        conv_iter = np.full((n, q), -1, dtype=np.int32)
        conv_weight = np.full((n, q), np.inf, dtype=np.float32)
        conv_obs = np.zeros((n, q, self.width), dtype=bool)
        conv_iter[:, 0] = ends[legs]
        conv_weight[:, 0] = np.where(conv_iter[:, 0] >= 0, 2.0, np.inf)
        if q > 1:
            conv_iter[:, 1] = np.where(conv_iter[:, 0] >= 0, ends[legs + 1], -1)
            conv_weight[:, 1] = np.where(conv_iter[:, 1] >= 0, 1.0, np.inf)
            conv_obs[:, 1] = conv_iter[:, 1:2] >= 0
        return {
            "conv_iter": conv_iter,
            "conv_weight": conv_weight,
            "conv_obs": conv_obs,
        }

    def close(self) -> None:
        self.closed = True


def test_decode_basis_counts_each_relay_configuration_at_each_legs_end(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Arrange
    data = _steane(monkeypatch, tmp_path)
    _RelayStandIn.built = []
    monkeypatch.setattr(
        _RelayStandIn, "width", build.context(data).circuit.num_observables
    )
    monkeypatch.setattr(build, "CheckpointRelay", _RelayStandIn)
    short = {**IBM, "name": "short", "gamma0_iters": 40, "leg_max_iter": 40}
    job = _relay_job(
        shots=64, iters=120, per_shot=True,
        configs=[{**IBM, "leg_max_iter": 10, "gamma0_iters": 20},
                 {**short, "variants": ["ladder"]}],
    )  # fmt: skip
    # Act
    out = bp_comparison.decode_basis(job, "Z", tmp_path / "shots")
    # Assert
    from decoder_eval.data import open_shots, shot_targets

    dataset = open_shots(next((tmp_path / "shots").iterdir()), build.context(data))
    zero = ~shot_targets(dataset, range(len(dataset))).any(axis=1)
    dataset.close()
    assert set(out["relay"]) == {"ibm", "short"}
    assert set(out["relay"]["ibm"]) == {"loss", "ladder", "lossless"}
    assert set(out["relay"]["short"]) == {"ladder"}
    for name, ends in [("ibm", list(range(20, 121, 10))), ("short", [40, 80, 120])]:
        leg = np.arange(32) % (len(ends) + 1)  # one call of 32 shots
        for counts in out["relay"][name].values():
            for k in range(len(ends)):
                took = leg <= k
                assert counts["correct"][k] == int(np.sum(took & zero)), (name, k)
                assert counts["wrong"][k] == int(np.sum(took & ~zero)), (name, k)
        shot = out["per_shot"][name]["ladder"]
        expected = np.array([*ends, -1])[leg]
        np.testing.assert_array_equal(shot["conv_iter"][:, 0], expected)
        np.testing.assert_array_equal(shot["conv_wrong"][:, 0], (expected >= 0) & ~zero)
    loss, ladder, lossless, short_ladder = _RelayStandIn.built
    assert loss.saw_loss and ladder.saw_loss and not lossless.saw_loss
    assert [r.knobs["blend"] for r in _RelayStandIn.built] == [0.0, 1.0, 0.0, 1.0]
    assert ladder.knobs["graph"] is short_ladder.knobs["graph"]  # built once
    assert ladder.knobs["layers"] == 24 and ladder.knobs["check_order"] == -2
    assert ladder.knobs["layer_shuffle"] == 1000001 and ladder.knobs["seed"] == 12345
    assert all(r.closed for r in _RelayStandIn.built)


def test_decode_basis_outputs_the_lightest_converged_leg_below_the_quorum(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Arrange: a quorum of 2; a shot's second converged leg is lighter and
    # all-one, so from that leg on it is the output, quorum reached or not
    data = _steane(monkeypatch, tmp_path)
    width = build.context(data).circuit.num_observables
    monkeypatch.setattr(_RelayStandIn, "width", width)
    monkeypatch.setattr(build, "CheckpointRelay", _RelayStandIn)
    job = _relay_job(
        shots=64, iters=60, per_shot=True,
        configs=[{**IBM, "gamma0_iters": 20, "leg_max_iter": 10, "quorum": 2,
                  "variants": ["ladder"]}],
    )  # fmt: skip
    # Act
    out = bp_comparison.decode_basis(job, "Z", tmp_path / "shots")
    # Assert
    from decoder_eval.data import open_shots, shot_targets

    dataset = open_shots(next((tmp_path / "shots").iterdir()), build.context(data))
    true = shot_targets(dataset, range(len(dataset)))
    dataset.close()
    zero, one = ~true.any(axis=1), true.all(axis=1)
    ends = [20, 30, 40, 50, 60]
    first = np.arange(32) % (len(ends) + 1)  # one call of 32 shots
    counts = out["relay"]["ibm"]["ladder"]
    for k in range(len(ends)):
        has = first <= k
        second = first + 1 <= k  # the lighter leg has converged by leg k
        right = np.where(second, one, zero)
        assert counts["correct"][k] == int(np.sum(has & right)), k
        assert counts["wrong"][k] == int(np.sum(has & ~right)), k
    shot = out["per_shot"]["ibm"]["ladder"]
    assert shot["conv_iter"].shape == (32, 2)
    np.testing.assert_array_equal(
        shot["conv_wrong"][:, 1], (shot["conv_iter"][:, 1] >= 0) & ~one
    )


def test_decode_basis_leaves_out_the_per_shot_results_unless_asked(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    data = _steane(monkeypatch, tmp_path)
    monkeypatch.setattr(
        _RelayStandIn, "width", build.context(data).circuit.num_observables
    )
    monkeypatch.setattr(build, "CheckpointRelay", _RelayStandIn)
    job = _relay_job(
        shots=8, iters=120, configs=[{**IBM, "gamma0_iters": 20, "leg_max_iter": 10}]
    )
    out = bp_comparison.decode_basis(job, "Z", tmp_path / "shots")
    assert "per_shot" not in out and set(out["relay"]) == {"ibm"}


def _per_basis(job: DictConfig) -> dict[str, dict[str, Any]]:
    n = len(bp_comparison.checkpoints(job))
    tally = {m: {"correct": [1] * n, "wrong": [0] * n} for m in bp_comparison.MODES}
    return {
        b: {
            "bp": {v: tally for v in job.variants},
            "layers": bp_comparison.layers_of(job, 1728),
            "seconds": 1.0,
        }
        for b in bp_comparison.BASES
    }


def test_the_json_has_the_layout_plot_bp_reads(tmp_path: Path) -> None:
    # Arrange
    cfg = composed(
        ["job=bp_comparison", "job.variants=[loss,ladder]", f"job.out_dir={tmp_path}"]
    )
    # Act
    path = bp_comparison.write(cfg, _per_basis(cfg.job), GIT, "H100", tmp_path / "run")
    # Assert
    run = json.loads(path.read_text())
    assert (tmp_path / "run" / path.name).read_text() == path.read_text()
    assert run["shots"] == {"X": 1000, "Z": 1000}
    assert run["seeds"] == {"X": 0, "Z": 1}
    assert run["bp"]["iterations"][-1] == 150
    assert set(run["bp"]) == {"iterations", "loss", "ladder"}
    assert run["bp"]["ladder"]["Z"]["latched"]["correct"][0] == 1
    assert run["decoders"]["variants"]["ladder"] == {
        "blend": 1.0,
        "loss_flags": True,
        "model": "ladder",
    }
    assert run["decoders"]["variants"]["loss"]["model"] == "linear"
    assert run["noise"]["loss"] == 0.00125
    assert run["noise"]["p_loss_two"] == 0.00125
    assert run["decoders"]["bp"]["layers"] == 224
    assert run["decoders"]["bp"]["layers_per_basis"] == {"X": 224, "Z": 224}
    assert run["decoders"]["loss_model"] == {"correlation_patches": True}
    assert "relay" not in run
    assert run["git"] == GIT
    assert not list(tmp_path.glob("*.npz"))  # plain BP writes no per-shot file


def _relay_per_basis(job: DictConfig, n: int = 4) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for b in bp_comparison.BASES:
        relay: dict[str, Any] = {}
        per_shot: dict[str, Any] = {}
        for s, named in bp_comparison.relay_settings(job):
            ends = s.checkpoints(int(job.iters))
            tally = {"correct": [1] * len(ends), "wrong": [0] * len(ends)}
            relay[s.name] = {v: tally for v in named}
            q = int(s.quorum)
            per_shot[s.name] = {
                v: {
                    "conv_iter": np.full((n, q), ends[0], dtype=np.int32),
                    "conv_weight": np.ones((n, q), dtype=np.float32),
                    "conv_wrong": np.zeros((n, q), dtype=bool),
                }
                for v in named
            }
        out[b] = {"relay": relay, "per_shot": per_shot, "layers": 24, "seconds": 2.0}
    return out


def test_a_relay_runs_json_holds_each_configuration_and_its_legs(
    tmp_path: Path,
) -> None:
    # Arrange
    cfg = composed(
        ["job=bp_comparison", "job.decoder=relay", "job.iters=500",
         "job.layers=colored", "job.variants=[loss,ladder,lossless]",
         "job.per_shot=true", f"job.out_dir={tmp_path}"]
    )  # fmt: skip
    cfg.job.relay = [IBM, {**IBM, "name": "lad", "quorum": 3, "variants": ["ladder"]}]
    # Act
    path = bp_comparison.write(
        cfg, _relay_per_basis(cfg.job), GIT, "H100", tmp_path / "run"
    )
    # Assert
    run = json.loads(path.read_text())
    assert "bp" not in run
    relay = run["decoders"]["relay"]
    assert (relay["passes"], relay["latch_every"], relay["iterations"]) == (1, 1, 500)
    assert relay["selection"] == "vanilla"
    assert (relay["check_order"], relay["layer_shuffle"]) == (-2, 1000001)
    assert relay["configs"]["ibm"] == {
        **{k: v for k, v in IBM.items() if k != "name"},
        "legs": 21, "variants": ["loss", "ladder", "lossless"],
    }  # fmt: skip
    assert relay["configs"]["lad"]["variants"] == ["ladder"]
    assert run["decoders"]["loss_model"] == {"correlation_patches": True}
    assert run["relay"]["ibm"]["iterations"] == list(range(80, 501, 20))
    assert set(run["relay"]["lad"]) == {"iterations", "ladder"}
    assert run["relay"]["ibm"]["lossless"]["X"]["correct"][0] == 1
    # the per-shot file, beside the JSON and in the run directory
    shots = np.load(path.with_name(path.stem + "_shots.npz"))
    assert set(shots.files) == {
        f"{c}/{v}/{b}/{k}"
        for c, vs in [("ibm", ["loss", "ladder", "lossless"]), ("lad", ["ladder"])]
        for v in vs for b in ("X", "Z")
        for k in ("conv_iter", "conv_weight", "conv_wrong")
    }  # fmt: skip
    assert shots["lad/ladder/Z/conv_iter"].tolist() == [[80] * 3] * 4
    assert (tmp_path / "run" / (path.stem + "_shots.npz")).exists()


def test_the_json_records_a_named_schedule_and_its_layers(tmp_path: Path) -> None:
    # Arrange
    cfg = composed(
        ["job=bp_comparison", "job.layers=serial", "job.correlation_patches=false",
         f"job.out_dir={tmp_path}"]
    )  # fmt: skip
    # Act
    path = bp_comparison.write(cfg, _per_basis(cfg.job), GIT, "H100", tmp_path / "run")
    # Assert
    run = json.loads(path.read_text())
    assert (
        path.name == "onebit4_dep0.00125_loss0.00125_150iters_bp_serial_2000shots.json"
    )
    assert run["decoders"]["bp"]["layers"] == "serial"
    assert run["decoders"]["bp"]["layers_per_basis"] == {"X": 1728, "Z": 1728}
    assert run["decoders"]["bp"]["check_order"] == 0


def test_the_json_records_the_colored_schedule_and_its_cut(tmp_path: Path) -> None:
    # Arrange
    cfg = composed(
        ["job=bp_comparison", "job.layers=colored", "job.correlation_patches=false",
         f"job.out_dir={tmp_path}"]
    )  # fmt: skip
    # Act
    path = bp_comparison.write(cfg, _per_basis(cfg.job), GIT, "H100", tmp_path / "run")
    # Assert
    run = json.loads(path.read_text())
    assert (
        path.name == "onebit4_dep0.00125_loss0.00125_150iters_bp_colored_2000shots.json"
    )
    assert run["decoders"]["bp"]["layers"] == "colored"
    assert run["decoders"]["bp"]["layers_per_basis"] == {"X": 24, "Z": 24}
    assert run["decoders"]["bp"]["check_order"] == -2


def test_the_local_launch_decodes_and_writes_no_eval_provenance(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Arrange
    calls: list[object] = []
    monkeypatch.setattr(
        bp_comparison, "run_local", lambda cfg, run_dir: calls.append(run_dir)
    )
    # Act
    code = deploy_main.launch(composed(["job=bp_comparison"]), tmp_path)
    # Assert
    assert code == 0
    assert calls == [tmp_path]
    assert not (tmp_path / "provenance.json").exists()


def test_the_modal_plan_names_two_containers_the_seeds_and_the_file(
    tmp_path: Path,
) -> None:
    cfg = composed(
        ["job=bp_comparison", "launcher=modal", "job.seed=100", "job.shots=1000000"]
    )
    plan = deploy_main.modal_plan(cfg, tmp_path, GIT)
    assert "bp_comparison_basis on GPU H100, 2 containers" in plan
    assert "seeds 100 and 101" in plan
    assert (
        "onebit4_dep0.00125_loss0.00125_150iters_bp_patches_1000000shots.json" in plan
    )
    assert "with correlation patches" in plan
    assert "no retry" in plan


def test_the_modal_plan_of_a_relay_run_counts_its_decodes(tmp_path: Path) -> None:
    cfg = composed(
        ["job=bp_comparison", "launcher=modal", "job.decoder=relay", "job.iters=500",
         "job.layers=colored", "job.variants=[loss,ladder,lossless]"]
    )  # fmt: skip
    cfg.job.relay = [IBM, {**IBM, "name": "lad", "variants": ["ladder"]}]
    plan = deploy_main.modal_plan(cfg, tmp_path, GIT)
    assert "4 relay decodes of every shot (2 configurations" in plan
    assert "not measured" in plan
    assert "configurations ibm, lad" in plan
    assert "_500iters_relay_colored_loss+ladder+lossless_patches_2000shots" in plan


def test_the_modal_plan_names_a_flooding_runs_file(tmp_path: Path) -> None:
    cfg = composed(["job=bp_comparison", "launcher=modal", "job.layers=flooding"])
    plan = deploy_main.modal_plan(cfg, tmp_path, GIT)
    assert (
        "onebit4_dep0.00125_loss0.00125_150iters_bp_flooding_patches_2000shots.json"
        in plan
    )


def test_submit_maps_both_bases_and_writes_the_json(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Arrange
    from test_deploy_modal_app import _fake_modal

    monkeypatch.setitem(sys.modules, "modal", _fake_modal())
    monkeypatch.delitem(sys.modules, "deploy.modal_app", raising=False)
    import importlib

    app = importlib.import_module("deploy.modal_app")
    cfg = composed(["job=bp_comparison", "launcher=modal", f"job.out_dir={tmp_path}"])
    seen: list[str] = []
    per_basis = _per_basis(cfg.job)

    def decode(job: DictConfig, basis: str, work_dir: str) -> dict[str, Any]:
        seen.append(basis)
        return per_basis[basis]

    monkeypatch.setattr(app.bp_comparison, "decode_basis", decode)
    uploads: list[object] = []
    monkeypatch.setattr(app, "upload_checkpoints", uploads.append)
    # Act
    app.submit(cfg, tmp_path / "run", GIT)
    # Assert
    assert seen == ["X", "Z"]
    assert not uploads
    (written,) = tmp_path.glob("*.json")
    assert json.loads(written.read_text())["gpu"] == "H100"
    sys.modules.pop("deploy.modal_app", None)


@pytest.mark.parametrize("layers", [8, "colored"])
def test_decode_basis_on_a_gpu_reads_bp_at_every_checkpoint(
    cupy: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, layers: object
) -> None:
    # Arrange
    _steane(monkeypatch, tmp_path, MILD_LOSS, rounds=6)
    job = _job(shots=256, iters=20, layers=layers, variants="[loss,ladder,lossless]")
    # Act
    out = bp_comparison.decode_basis(job, "Z", tmp_path / "shots")
    # Assert
    accepted = {}
    for variant, counts in out["bp"].items():
        latched = np.add(counts["latched"]["correct"], counts["latched"]["wrong"])
        assert np.all(np.diff(latched) >= 0), variant  # a latched shot stays accepted
        accepted[variant] = int(latched[-1])
    # at mild loss BP converges most shots; blind to the loss flags, fewer
    assert accepted["loss"] > 64 and accepted["ladder"] > 64, accepted
    assert accepted["lossless"] <= max(accepted["loss"], accepted["ladder"]), accepted


def test_decode_basis_on_a_gpu_reads_the_relay_at_every_legs_end(
    cupy: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Arrange: pair loss, so ladder relay BP runs the correlation patches
    pair_loss = dataclasses.replace(MILD_LOSS, loss_two_corr=0.5)
    _steane(monkeypatch, tmp_path, pair_loss, rounds=6)
    job = _relay_job(
        shots=256, iters=60, per_shot=True,
        configs=[{**IBM, "gamma0_iters": 20, "leg_max_iter": 10},
                 {**IBM, "name": "q3", "gamma0_iters": 20, "leg_max_iter": 10,
                  "quorum": 3}],
    )  # fmt: skip
    # Act
    out = bp_comparison.decode_basis(job, "Z", tmp_path / "shots")
    # Assert
    accepted = {}
    for name, by_variant in out["relay"].items():
        for variant, counts in by_variant.items():
            total = np.add(counts["correct"], counts["wrong"])
            assert np.all(np.diff(total) >= 0), (name, variant)  # an accept stays
            shot = out["per_shot"][name][variant]
            conv = shot["conv_iter"] >= 0
            # an output wherever a leg converged, quorum reached or not
            assert int(total[-1]) == int(conv.any(axis=1).sum())
            assert set(shot["conv_iter"][conv].tolist()) <= {20, 30, 40, 50, 60}
            # the legs are recorded in order, padded at the end
            later = conv[:, 1:]
            assert np.all(conv[:, :-1] | ~later)  # padded at the end only
            assert np.all(np.diff(shot["conv_iter"], axis=1)[later] > 0)
            assert not np.any(shot["conv_wrong"] & ~conv)
            accepted[name, variant] = int(total[-1])
    # at mild loss the relay converges most shots; vanilla, a quorum of 3
    # outputs wherever one of 1 does (both run the same legs up to it)
    assert accepted["ibm", "ladder"] > 64, accepted
    assert accepted["q3", "ladder"] == accepted["ibm", "ladder"], accepted
