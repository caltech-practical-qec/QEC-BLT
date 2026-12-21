"""
The shipped `deploy/conf`: every cascade composes with every data config of its
shape, and each data config matches its dataset on disk.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
from deploy_conf import CONF, ROOT, composed
from omegaconf import DictConfig, OmegaConf

CASCADES = sorted(p.stem for p in (CONF / "cascade").glob("*.yaml"))
DATA = sorted(p.stem for p in (CONF / "data").glob("*.yaml"))


def _dataset(data: str) -> tuple[DictConfig, Path]:
    """
    The config of data config `data` and its dataset's directory, as a run reads it.

    Skips the test when the dataset is absent.
    """
    from deploy import jobs

    cfg = composed([f"data={data}"])
    path = ROOT / jobs.dataset_path(cfg)
    if not (path / "meta.json").is_file():
        pytest.skip(
            f"no dataset of data={data}: {path / 'meta.json'} is missing. Datasets "
            f"are read under data_root ({ROOT / str(cfg.data_root)}: "
            "$DECODE_DATA_ROOT, else data/precomputed of the repository); set "
            "DECODE_DATA_ROOT to the folder that holds them, or sample this one "
            f"with `python -m deploy.main job=datagen data={data}`"
        )
    return cfg, path


def _shape(group: str, name: str) -> str:
    return str(composed([f"{group}={name}"])[group].shape)


PAIRS = [
    (cascade, data)
    for cascade in CASCADES
    for data in DATA
    if _shape("cascade", cascade) == _shape("data", data)
]


def test_the_shipped_groups_hold_the_required_configs() -> None:
    bodies = [
        "ml_only",
        "ml5_relay1ms_ml",
        "ml5_relay2ms_ml",
        "ml5_relay4ms_ml",
        "ml5_relay8ms_ml",
    ]
    # the ML ablations of the window decoder, decoded as ml_only is, and the two
    # BP-first full-shot cascades the launch scripts select
    ablations = {
        "ml_only_joint_window_lossy",
        "ml_only_no_osd_window_lossy",
        "bp_relay1ms_ml_full_shot_lossy",
        "bp_relay8ms_ml_full_shot_lossy",
    }
    assert set(CASCADES) == ablations | {
        f"{b}_{shape}_lossy" for b in bodies for shape in ("window", "full_shot")
    }
    assert len([d for d in DATA if _shape("data", d) == "stream"]) == 15
    for group in ("job", "launcher"):
        assert (CONF / group).is_dir()


@pytest.mark.parametrize("cascade, data", PAIRS)
def test_every_cascade_composes_with_every_data_config_of_its_shape(
    cascade: str, data: str
) -> None:
    # Act
    cfg = composed([f"cascade={cascade}", f"data={data}"])
    # Assert: every interpolation resolves
    for entry in cfg.cascade.entries:
        assert entry._target_.startswith("deploy.build.")
        assert entry.batch_size >= 1
        if entry._target_.endswith("ml_stage"):
            assert entry.config.endswith(f"mem{cfg.data.params.memory_basis}_large")
    assert cfg.data.lookback_blocks == 1


#: the cascades whose PROLOGUE and EPILOGUE windows the paper eval run decodes
#: with one decoder, so that two of them differ in their BODY windows alone
PAIRED_BOUNDARY = [
    "ml_only_window_lossy",
    "ml_only_joint_window_lossy",
    "ml_only_no_osd_window_lossy",
    *(f"ml5_relay{n}ms_ml_window_lossy" for n in (1, 2, 4, 8)),
]


@pytest.mark.parametrize("cascade", PAIRED_BOUNDARY)
def test_the_paired_cascades_decode_boundary_windows_with_relay_8ms_then_the_fallback(
    cascade: str,
) -> None:
    # Act
    entries = composed([f"cascade={cascade}"]).cascade.entries
    boundary = [e for e in entries if list(e.get("kinds", [])) != ["body"]]
    reference = composed(["cascade=ml_only_window_lossy"]).cascade.entries
    # Assert
    assert [(e._target_.rsplit(".", 1)[1], e.config) for e in boundary] == [
        ("alg_stages", "loss_relay_vote_8ms_2026_11"),
        ("alg_block", "loss_fallback_cpu_ip_2026_11"),
    ]
    assert all(list(e.kinds) == ["prologue", "epilogue"] for e in boundary)
    assert boundary == [e for e in reference if list(e.get("kinds", [])) != ["body"]]
    assert entries[0] == boundary[0] and entries[-1] == boundary[1]


@pytest.mark.parametrize(
    ("cascade", "config", "is_joint", "has_osd"),
    [
        (
            "ml_only_window_lossy",
            "window_lp_gross144_final_v1_lossy_mem{b}_large",
            0,
            1,
        ),
        (
            "ml_only_no_osd_window_lossy",
            "window_lp_gross144_final_v1_lossy_no_osd_mem{b}_large",
            0,
            0,
        ),
        (
            "ml_only_joint_window_lossy",
            "joint_window_lp_gross144_ablation_v1_lossy_mem{b}_large",
            1,
            1,
        ),
    ],
)
def test_an_ablation_cascade_is_ml_only_with_another_window_model(
    cascade: str, config: str, is_joint: int, has_osd: int
) -> None:
    # Arrange
    data = "data=gross144_prod_onebit4_r100000_dep1e-3_lossy_Z"
    base = composed(["cascade=ml_only_window_lossy", data]).cascade.entries
    ml_dir = CONF.parents[1] / "src" / "ml_decoder" / "configs"
    # Act
    entries = composed([f"cascade={cascade}", data]).cascade.entries
    (ml,) = [e for e in entries if e._target_.endswith("ml_stage")]
    raw = json.loads((ml_dir / f"{ml.config}.json").read_text())
    reference = json.loads((ml_dir / f"{base[1].config}.json").read_text())
    # Assert: the baseline's cascade but for the ML config, which differs from the
    # baseline's in the model (joint) or in the imprint OSD alone
    assert ml.config == config.format(b="Z")
    assert [e for e in entries if e != ml] == [base[0], base[2]]
    assert {k: v for k, v in ml.items() if k != "config"} == {
        k: v for k, v in base[1].items() if k != "config"
    }
    assert ("joint_model" in raw, raw["imprint_osd"]) == (bool(is_joint), bool(has_osd))
    if not is_joint:
        assert raw | {"imprint_osd": True} == reference


@pytest.mark.parametrize("job", ["eval", "latency", "datagen", "upload"])
@pytest.mark.parametrize("launcher", ["local", "modal"])
def test_every_job_composes_with_every_launcher(job: str, launcher: str) -> None:
    cfg = composed([f"job={job}", f"launcher={launcher}"])
    assert cfg.job.name == job and cfg.launcher.name == launcher


@pytest.mark.parametrize("data", DATA)
def test_each_data_config_holds_qec_atom_s_params_and_noise(data: str) -> None:
    """
    The config's params are QEC-Atom's with native basis Z, and its noise is
    QEC-Atom's fields, each in [0, 1].
    """
    from qec_atom.experiment import AtomicNoiseParams, MemoryCircuitParams

    from deploy import build

    # Arrange
    cfg = composed([f"data={data}"]).data
    params = OmegaConf.to_container(cfg.params)
    noise = OmegaConf.to_container(cfg.noise)
    assert isinstance(params, dict) and isinstance(noise, dict)
    # Act: QEC-Atom's constructors refuse a field they do not have, and its
    # noise a value outside [0, 1]
    built = dataclasses.asdict(MemoryCircuitParams(**params))  # type: ignore[arg-type]
    AtomicNoiseParams(**noise)  # type: ignore[arg-type]
    # Assert
    assert built == params | {"native_basis": "Z"}
    assert cfg.shape in ("stream", "full_shot")
    assert build.code_file(str(cfg.code)).is_file()


@pytest.mark.parametrize("data", DATA)
def test_each_data_config_names_its_dataset_s_params_size_and_seed(data: str) -> None:
    # Arrange
    cfg, path = _dataset(data)
    meta = json.loads((path / "meta.json").read_text())
    # Assert
    assert (meta["num_shots"], meta["seed"]) == (cfg.data.num_shots, cfg.data.seed)
    if cfg.data.shape == "stream":
        params = dict(meta["stream"]["params"])
        assert params.pop("native_basis") == "Z"
        assert params == dict(cfg.data.params)
        assert meta["is_lossy"] == (cfg.data.noise.p_loss_two > 0)


#: the noise keys a rung sets to p; the idle ones get p / 10
RUNG_KEYS = (
    "p_reset p_meas p_data_meas p_dep_single p_dep_two p_loss_single p_loss_two"
).split()
IDLE_KEYS = ("p_dep_idle", "p_loss_idle")


def _count_token(num_shots: int) -> str:
    """The dataset name's count: 1000 -> 1k, 1000000 -> 1M."""
    mega, kilo = 10**6, 10**3
    if num_shots % mega == 0:
        return f"{num_shots // mega}M"
    if num_shots % kilo == 0:
        return f"{num_shots // kilo}k"
    return str(num_shots)


#: the paper eval run: level name -> (p, rounds of a stream, full shots a basis)
PRODUCTION_LEVELS = {
    "5e-4": (0.0005, 1_000_000, 1_200_000_000),
    "7e-4": (0.0007, 100_000, 400_000_000),
    "1e-3": (0.001, 100_000, 60_000_000),
    "1p25e-3": (0.00125, 10_000, 15_000_000),
    "1p5e-3": (0.0015, 10_000, 5_000_000),
    "2e-3": (0.002, 1000, 1_000_000),
    "2p5e-3": (0.0025, 1000, 300_000),
}
#: full-shot levels with no stream config (1000-round streams saturate there):
#: level name -> (p, full shots a basis)
FULL_SHOT_ONLY_LEVELS = {"3e-3": (0.003, 100_000)}
PRODUCTION_DATA = [
    (level, basis, f"gross144_prod_onebit4_r{rounds}_dep{level}_lossy_{basis}")
    for level, (_, rounds, _) in PRODUCTION_LEVELS.items()
    for basis in ("X", "Z")
]
#: the seed blocks of the run's datasets, one seed per (level, basis)
STREAM_SEEDS = range(2801, 2815)
FULL_SHOT_SEEDS = range(2901, 2917)
#: windows of 10 rounds that a stream config holds per full shot of its level
ROUNDS_PER_SHOT = 10


def _full_shot_name(level: str, basis: str) -> str:
    """The full-shot config of a level: one dataset however many shots it holds."""
    return f"gross144_prod_onebit4_r12_dep{level}_lossy_{basis}"


def _assert_level_noise(cfg: DictConfig, p: float) -> None:
    for key in RUNG_KEYS:
        assert cfg.noise[key] == pytest.approx(p), key
    for key in IDLE_KEYS:
        assert cfg.noise[key] == pytest.approx(p / 10), key
    assert cfg.noise.loss_two_corr == 0.5


@pytest.mark.parametrize("level, basis, data", PRODUCTION_DATA)
def test_each_production_stream_config_follows_its_level_and_names_its_size(
    level: str, basis: str, data: str
) -> None:
    # Arrange
    shipped = composed(["data=gross144_onebit4_r1000_lossy_Z"]).data
    p, rounds, shots = PRODUCTION_LEVELS[level]
    # Act
    cfg = composed([f"data={data}"]).data
    # Assert
    _assert_level_noise(cfg, p)
    assert set(cfg.noise) == set(shipped.noise)
    assert dict(cfg.params) == dict(shipped.params) | {
        "memory_basis": basis,
        "num_rounds": rounds,
    }
    assert (cfg.code, cfg.shape, cfg.lookback_blocks) == (
        "gross_144_12_12",
        "stream",
        1,
    )
    assert cfg.num_shots * rounds == shots * ROUNDS_PER_SHOT
    assert cfg.path == (
        f"gross_144_12_12/streams/mem{basis}_r{rounds}_onebit4_dep_{level}"
        f"_loss_{level}_{_count_token(cfg.num_shots)}_s{cfg.seed}"
    )


@pytest.mark.parametrize("level", [*PRODUCTION_LEVELS, *FULL_SHOT_ONLY_LEVELS], ids=str)
@pytest.mark.parametrize("basis", ["X", "Z"])
def test_each_production_full_shot_config_follows_its_level_and_names_its_size(
    level: str, basis: str
) -> None:
    # Arrange
    p, *_, shots = (PRODUCTION_LEVELS | FULL_SHOT_ONLY_LEVELS)[level]
    neighbour = composed(["data=gross144_onebit4_r12_dep2e-3_lossy_Z"]).data
    # Act
    cfg = composed([f"data={_full_shot_name(level, basis)}"]).data
    # Assert: one dataset of the level's shots, no chunks
    assert not [d for d in DATA if d.startswith(f"{_full_shot_name(level, basis)}_c")]
    _assert_level_noise(cfg, p)
    assert set(cfg.noise) == set(neighbour.noise)
    assert dict(cfg.params) == dict(neighbour.params) | {"memory_basis": basis}
    assert (cfg.code, cfg.shape, cfg.lookback_blocks) == (
        "gross_144_12_12",
        "full_shot",
        1,
    )
    assert cfg.num_shots == shots
    assert cfg.path == (
        f"gross_144_12_12/mem{basis}_r12_onebit4_dep_{level}_loss_{level}"
        f"_{_count_token(shots)}_s{cfg.seed}"
    )


def test_no_two_datasets_of_different_seed_or_size_share_a_path() -> None:
    # a shared path would decode whichever dataset was sampled there first
    by_path: dict[str, set[tuple[int, int]]] = {}
    for data in DATA:
        cfg = composed([f"data={data}"]).data
        by_path.setdefault(cfg.path, set()).add((cfg.num_shots, cfg.seed))
    assert {p: v for p, v in by_path.items() if len(v) > 1} == {}


def test_a_full_shot_only_level_has_no_stream_config() -> None:
    for level in FULL_SHOT_ONLY_LEVELS:
        assert not [d for d in DATA if f"_dep{level}_lossy" in d and "_r12_" not in d]


def test_each_production_dataset_has_a_seed_of_its_own_in_the_runs_blocks() -> None:
    # Arrange
    streams = [composed([f"data={d}"]).data for _, _, d in PRODUCTION_DATA]
    shots = [
        composed([f"data={_full_shot_name(level, basis)}"]).data
        for level in [*PRODUCTION_LEVELS, *FULL_SHOT_ONLY_LEVELS]
        for basis in ("X", "Z")
    ]
    others = {
        int(composed([f"data={d}"]).data.seed)
        for d in DATA
        if not d.startswith("gross144_prod_")
    }
    # Act
    stream_seeds = sorted(int(c.seed) for c in streams)
    shot_seeds = sorted(int(c.seed) for c in shots)
    # Assert: X and Z of a level do not share a seed, and no other data config's
    # seed is reused
    assert stream_seeds == list(STREAM_SEEDS)
    assert shot_seeds == list(FULL_SHOT_SEEDS)
    assert not (set(stream_seeds) | set(shot_seeds)) & others


@pytest.mark.slow
@pytest.mark.parametrize("data", DATA)
def test_each_data_config_opens_its_dataset_against_its_context(data: str) -> None:
    """The circuits of the config's context are the dataset's (noise included)."""
    from decoder_eval.data import open_shots, open_streams
    from deploy import build

    # Arrange
    cfg, path = _dataset(data)
    # Act
    context = build.context(cfg.data)
    # Assert: refused with ValueError otherwise
    if cfg.data.shape == "stream":
        open_streams(path, context, 3, 3).dataset.close()  # type: ignore[arg-type]
    else:
        open_shots(path, context).close()  # type: ignore[arg-type]


#: the two forms a relay stop's cascade comes in
RELAY_FORMS = (
    "ml5_relay{n}ms_ml_window_lossy",
    "ml5_relay{n}ms_ml_full_shot_lossy",
)


@pytest.mark.parametrize("form", RELAY_FORMS)
def test_the_relay_cascades_of_a_form_differ_in_their_config_alone(form: str) -> None:
    from omegaconf import OmegaConf

    # Arrange: the four stops' files of one form, as text and parsed
    stops = (1, 2, 4, 8)
    paths = {n: CONF / "cascade" / f"{form.format(n=n)}.yaml" for n in stops}
    bodies = {
        n: OmegaConf.to_container(OmegaConf.load(p), resolve=False)
        for n, p in paths.items()
    }

    # Assert: with its own config's name put for the 8 ms one's, each file's
    # content (comments apart) is the 8 ms file's. The ML-first window form
    # keeps the 8 ms config on its boundary windows at every stop.
    boundary = ["prologue", "epilogue"]
    is_fixed = [
        form.startswith("ml5_") and entry.get("kinds") == boundary
        for entry in bodies[8]["entries"]
    ]
    assert json.dumps(bodies[8]).count("loss_relay_vote_8ms_2026_11") >= 1
    for n in stops:
        named = [
            entry
            if fixed
            else json.loads(
                json.dumps(entry).replace(
                    "loss_relay_vote_8ms_2026_11", f"loss_relay_vote_{n}ms_2026_11"
                )
            )
            for entry, fixed in zip(bodies[8]["entries"], is_fixed, strict=True)
        ]
        assert bodies[n] == bodies[8] | {"entries": named}
