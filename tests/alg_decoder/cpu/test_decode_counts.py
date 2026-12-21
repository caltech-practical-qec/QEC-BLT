"""
The CPU engine end to end, statistically: logical errors and convergence on
real DEMs against recorded counts.

Last-bit differences between builds flip shots near a decision boundary, so
no per-shot result is pinned; a wrong factor or a lost mechanism moves the
counts far outside the reference's binomial spread, a rounding difference does
not.

Cells: the r04 and Steane DEMs (`decode_contexts`) under the engine
configurations `CONFIGS` (flat CPU-stack keys, `legacy_specs.engine`); the
correlation patches change only the ladder, so they are decoded under the
ladder configurations alone. Shots (`shots`) are drawn from the DEM alone: each
loses one correlated pair's two wires and `N_LOST` - 2 random others, errors
fire at `SCALE` times their probability, and decoding uses the masked priors at
blend 1. A cell passes when both counts lie in the central `LEVEL` binomial
interval at the reference's rate (`fixtures/decode_counts.json`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pytest
import scipy.sparse as sp
from cpu_batch import decode_batch
from legacy_specs import engine

if TYPE_CHECKING:
    from alg_decoder.dem_tools.context import DemContext

FIXTURE = Path(__file__).parent / "fixtures" / "decode_counts.json"
#: the binomial interval a candidate's count must fall in
LEVEL = 0.999
#: shots per DEM: every cell of one DEM decodes the same shots
N_SHOTS = {"r04": 800, "steane": 3000}
#: wires each shot loses: one correlated pair's two, and the rest at random
N_LOST = {"r04": 6, "steane": 12}
#: how much likelier than the DEM's own each error is drawn, so that shots
#: fail and err often enough to count (Steane fails enough from its loss)
SCALE = {"r04": 4.0, "steane": 1.0}
SEED = 2026

#: Starved tiers, so shots reach every block.
SMALL_TIERS: dict[str, Any] = {
    "phase0_variants": [("std", 1.0, 0.0, 0), ("hot", 1.3, 0.1, 1000)],
    "phase0_iters": 4,
    "phase1_priors": [1.0, 0.7],
    "phase1_runs": 2,
    "phase1_iters": 5,
    "phase2_variants": [(1.0, 0.0), (0.8, 0.3)],
    "phase2_runs": 2,
    "phase2_iters": 5,
    "phase3_single_variants": [("a", 0.9, 8, 0.3, 0.99), ("b", 1.1, 8, 0.0, 0.9)],
    "phase3_n_seeds": 2,
    "phase3_relay": [("r", 1.0, 0.2, 8, 60, 0.99)],
}

#: The engine configurations, as the CPU stack's flat keys (module docstring).
CONFIGS: dict[str, dict[str, Any]] = {
    "small": SMALL_TIERS,
    "quorum2": {**SMALL_TIERS, "phase2_quorum": 2, "phase2_stop_nconv": 3},
    "relay_mem": {**SMALL_TIERS, "phase2_relay_kind": "mem"},
    "pershot": SMALL_TIERS,
    "ladder": {**SMALL_TIERS, "loss_mode": "ladder"},
    "ladder_mem": {
        **SMALL_TIERS,
        "loss_mode": "ladder",
        "phase2_relay_kind": "mem",
        "phase2_mem_ladder": True,
    },
}
#: the configurations decoded with the patches on
PATCHED = ("ladder", "ladder_mem")
#: every cell: `(dem, config, patches)`
CELLS = [
    (dem, name, patches)
    for dem in N_SHOTS
    for name in CONFIGS
    for patches in (False, True)
    if name in PATCHED or not patches
]


def cell_key(dem: str, name: str, patches: bool) -> str:
    """A cell's key in the reference: `r04/ladder/patched`."""
    return f"{dem}/{name}/{'patched' if patches else 'plain'}"


def load_dem(dem: str) -> DemContext:
    """The `DemContext` of a cell's DEM (module docstring)."""
    from decode_contexts import r04_dem, steane_dem

    return r04_dem() if dem == "r04" else steane_dem()


def shots(
    dem: DemContext, n_shots: int, n_lost: int, scale: float, seed: int
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.bool_], npt.NDArray[np.uint8]]:
    """
    Draw lossy shots from a DEM alone (module docstring): only its own
    fields are read, so every build decodes the same shots.

    Args:
        dem: The DEM.
        n_shots: Number of shots.
        n_lost: Wires each shot loses, a correlated pair's two included.
        scale: How much likelier than the DEM's own each error is drawn.
        seed: The draw's seed.

    Returns:
        `(det_values, meas_lost, obs)`: uint8 `[n_shots, n_det]`, bool
        `[n_shots, n_meas]` and the drawn errors' observables, uint8
        `[n_shots, n_obs]`.

    """
    rng = np.random.default_rng(seed)
    wires = np.asarray(dem.wire_meas, dtype=np.int64)
    pairs = np.asarray(dem.corr_wire, dtype=np.int64).reshape(-1, 2)
    pairs = pairs[(pairs >= 0).all(axis=1)]
    meas_lost = np.zeros((n_shots, int(dem.num_measurements)), dtype=bool)
    for b in range(n_shots):
        pair = wires[pairs[rng.integers(len(pairs))]]
        rest = rng.choice(wires, size=n_lost - 2, replace=False)
        meas_lost[b, np.concatenate([pair, rest])] = True
    p_loss = 1.0 / (1.0 + np.exp(np.asarray(dem.cond_llr, dtype=np.float64)))
    p = np.concatenate(
        [
            np.broadcast_to(
                np.asarray(dem.pauli_p, dtype=np.float64), (n_shots, len(dem.pauli_p))
            ),
            np.where(meas_lost[:, np.asarray(dem.mech_meas)], p_loss, 0.0),
        ],
        axis=1,
    )
    err = (rng.random(p.shape) < np.clip(scale * p, 0.0, 0.5)).astype(np.uint8)
    H, L = sp.csr_matrix(dem.H_csr), sp.csr_matrix(dem.L_csr)
    det = ((H @ err.T).T % 2).astype(np.uint8)
    obs = ((L @ err.T).T % 2).astype(np.uint8)
    return det, meas_lost, obs


def jitter(priors: npt.NDArray[np.float64], n_pauli: int) -> npt.NDArray[np.float64]:
    """
    `pershot`'s priors: each shot's Pauli priors times a lognormal (seed 777);
    the loss priors as masked, so a frozen mechanism stays frozen.
    """
    rng = np.random.default_rng(777)
    out = np.array(priors, dtype=np.float64)
    noise = rng.lognormal(0.0, 0.5, size=(out.shape[0], n_pauli))
    out[:, :n_pauli] = np.clip(out[:, :n_pauli] * noise, 1e-6, 0.5)
    return out


def count(dem_name: str, name: str, patches: bool) -> dict[str, int]:
    """
    Decode one cell on this build: its logical errors and converged shots.

    Args:
        dem_name: "r04" or "steane".
        name: The configuration (`CONFIGS`).
        patches: Decode under the correlation patches.

    Returns:
        `{"shots", "logical_errors", "converged"}`.

    """
    from alg_decoder.loss.graph import factor_graph
    from alg_decoder.loss.loss_model import LossModel
    from alg_decoder.loss.masking import llr_to_priors, loss_masks

    dem = load_dem(dem_name)
    n = N_SHOTS[dem_name]
    det, meas_lost, obs = shots(dem, n, N_LOST[dem_name], SCALE[dem_name], SEED)
    g = factor_graph(dem, LossModel(correlation_patches=patches))
    llr, _ = loss_masks(g, meas_lost, blend_alpha=1.0)
    psp = llr_to_priors(llr)
    if name == "pershot":
        psp = jitter(psp, g.num_mech_pauli)
    dec = engine(
        g.H_csr,
        llr_to_priors(g.channel_llr_base),
        CONFIGS[name],
        L=g.L_csr,
        ladder_ctx=g,
    )
    r = decode_batch(dec, det, n_threads=8, per_shot_priors=psp)
    pred = (g.L_csr @ np.asarray(r.preds, dtype=np.uint8).T).T % 2
    return {
        "shots": n,
        "logical_errors": int((pred != obs).any(axis=1).sum()),
        "converged": int(np.asarray(r.converged).sum()),
    }


@pytest.fixture(scope="module")
def reference() -> dict[str, dict[str, int]]:
    ref: dict[str, dict[str, int]] = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return ref


@pytest.mark.slow
@pytest.mark.parametrize(
    ("dem", "name", "patches"), CELLS, ids=[cell_key(*c) for c in CELLS]
)
def test_the_counts_are_the_references(
    reference: dict[str, dict[str, int]], dem: str, name: str, patches: bool
) -> None:
    from scipy.stats import binom

    want = reference[cell_key(dem, name, patches)]
    got = count(dem, name, patches)
    assert got["shots"] == want["shots"]
    n = want["shots"]
    for what in ("logical_errors", "converged"):
        lo, hi = binom.interval(LEVEL, n, want[what] / n)
        assert lo <= got[what] <= hi, (
            f"{what}: {got[what]} of {n} shots, the reference's {want[what]} "
            f"gives [{lo:.0f}, {hi:.0f}] at {LEVEL}"
        )


def test_the_reference_covers_every_cell_and_counts_something(
    reference: dict[str, dict[str, int]],
) -> None:
    """
    A reference where nothing errs or everything converges checks nothing:
    every cell must err on some shots and fail on some.
    """
    assert set(reference) == {cell_key(*c) for c in CELLS}
    for key, c in reference.items():
        assert c["shots"] == N_SHOTS[key.split("/")[0]], key
        assert 0 < c["logical_errors"] < c["shots"], (key, c)
        assert 0 < c["converged"] < c["shots"], (key, c)


# The engine on a toy code, twice: same machine, same process, same bytes.

#: a small LDPC-ish code: big enough for BP to have real structure
N_CHECKS, N_VARS, COL_W, N_TOY = 30, 60, 3, 40


def toy_problem() -> tuple[Any, Any, npt.NDArray[np.float64], npt.NDArray[np.uint8]]:
    """The toy code's `(H, L, priors, det_values)`, H and L CSR."""
    rng = np.random.default_rng(12345)
    cols = np.zeros((N_CHECKS, N_VARS), dtype=np.uint8)
    for v in range(N_VARS):
        cols[rng.choice(N_CHECKS, size=COL_W, replace=False), v] = 1
    # quorum needs L for coset keys; two random logicals are enough structure
    L = sp.csr_matrix((rng.random((2, N_VARS)) < 0.3).astype(np.uint8))
    errs = np.zeros((N_TOY, N_VARS), dtype=np.uint8)
    for i in range(N_TOY):
        w = 1 + (i % 6)  # weights 1..6: easy shots and hopeless ones
        errs[i, rng.choice(N_VARS, size=w, replace=False)] = 1
    det = ((errs @ cols.T) % 2).astype(np.uint8)
    return sp.csr_matrix(cols), L, np.full(N_VARS, 0.01), det


def test_deterministic_across_runs() -> None:
    H, L, priors, det = toy_problem()
    runs = [
        decode_batch(engine(H, priors, SMALL_TIERS, L=L), det, n_threads=1)
        for _ in range(2)
    ]
    np.testing.assert_array_equal(runs[0].preds, runs[1].preds)
    np.testing.assert_array_equal(runs[0].methods, runs[1].methods)
