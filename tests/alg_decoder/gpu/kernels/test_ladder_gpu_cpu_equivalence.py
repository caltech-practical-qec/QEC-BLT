"""
The GPU and CPU ladder sweeps run the same algorithm on the same factor graph.

One ladder sweep (with correlation, several flooding steps) of the GPU kernels,
through `LadderSweepGpu`, against the C sweep on the same graph and check-side
evidence, lane by lane: a lost wire's columns agree, an inactive one's are
untouched. The soft merge has no C sweep; its kernels are held to exact
enumeration of each wire (`sweep_cases.exact_soft_wire`).

Two backends: `host` compiles the CUDA text as C++ and runs it thread by thread
(`tests/cuda_host.py`); `cuda` runs on a GPU (marked `gpu`). The BP schedule
around the sweep is not compared: GPU T1 is layered, the CPU kernel check-serial.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import itertools
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
import scipy.sparse as sp
from cuda_host import compiler, fake_cupy
from graph_sweeps import GraphSweeps
from ladder_dems import Cell, LocRound, LocWire, general_dem, location_dem
from sweep_cases import exact_soft_wire, general_wires, location_wires, twinned_dem

from alg_decoder.loss.graph import factor_graph
from alg_decoder.loss.loss_model import LossModel
from alg_decoder.loss.masking import FROZEN_THR

#: |GPU - CPU| per column: float32 with -ffast-math on the C side, and the
#: device's libm and fused multiply-adds on the GPU.
TOL = {"host": 1e-5, "cuda": 1e-4}
#: The sweep's clip, and the stages' ceiling on what it writes.
LLR_MAX, MAX_OUT = 20.0, 17.0
CORRELATION = LossModel(correlation_patches=True)


@pytest.fixture(params=["host", pytest.param("cuda", marks=pytest.mark.gpu)])
def backend(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Any:
    """
    The `cupy` the sweeper runs on: the host stand-in (skipped without a C++
    compiler), or the real one (skipped or failed per `gpu_gate`).
    """
    if request.param == "host":
        if compiler() is None:
            pytest.skip("no C++ compiler: the host emulation cannot build")
        cp = fake_cupy()
        monkeypatch.setitem(sys.modules, "cupy", cp)
        return cp
    from gpu_gate import require_cupy

    return require_cupy()


def _columns(g: Any) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """The graph's node columns, and each loss column's wire."""
    nodes = np.union1d(g.common_mech, g.member_mechs).astype(np.int64)
    wire_of = {int(m): w for w, m in enumerate(g.wire_meas)}
    col_wire = np.full(g.num_mech, -1, dtype=np.int64)
    col_wire[g.num_mech_pauli :] = [wire_of.get(int(m), -1) for m in g.mech_meas]
    return nodes, col_wire


def _sweep(
    cp: Any,
    sweeper: Any,
    lam: npt.NDArray[np.float32],
    live: npt.NDArray[np.bool_],
) -> npt.NDArray[np.float32]:
    """
    One `emit` on lanes whose live columns read `lam` as their check-side
    evidence (prior 0, posterior lam) and whose others sit frozen at 20.
    """
    prior = np.where(live, 0.0, 20.0).astype(np.float32)
    prior_d = cp.asarray(prior)
    post_d = cp.asarray(np.ascontiguousarray(prior + lam))
    sweeper.emit(prior_d, post_d, lam.shape[1])
    return np.asarray(cp.asnumpy(prior_d))


def _against_c(
    cp: Any, name: str, g: Any, *, seed: int, steps: int = 1, soft_idle: bool = False
) -> None:
    """
    `steps` sweeps of the GPU kernels and of the C sweep (plain, or patched
    with g's pairs) on 3 lanes: lane 0 loses every wire, the others ~70%.
    With `soft_idle` the soft section is compiled in with no soft edge.
    """
    from alg_decoder.gpu.kernels.sweep import LadderSweepGpu

    rng = np.random.default_rng(seed)
    n, n_P, B = g.num_mech, g.num_mech_pauli, 3
    nodes, col_wire = _columns(g)
    wa = rng.random((g.num_wires, B)) < 0.7
    wa[:, 0] = True
    live = np.zeros((n, B), dtype=bool)
    live[n_P:] = wa[col_wire[n_P:]] & (col_wire[n_P:] >= 0)[:, None]
    max_out = MAX_OUT if soft_idle else LLR_MAX
    sweeper = LadderSweepGpu(g, bw=2, max_out=max_out, frozen_thr=FROZEN_THR)
    if soft_idle:
        sweeper.enable_soft(_idle_tables(g))
    sweeper.set_active(wa, B)
    patched = g.corr is not None and g.corr.num_pairs > 0
    assert sweeper.mechanisms == ("soft",) * soft_idle + ("patch",) * patched
    if patched:
        act = wa[g.corr.wire[:, 0]] & wa[g.corr.wire[:, 1]]
        cpu = [GraphSweeps(g, act[:, b]) for b in range(B)]
    else:
        cpu = [GraphSweeps(g) for _ in range(B)]
    tol = TOL["host" if isinstance(cp.zeros(1), np.ndarray) else "cuda"]
    moved = 0
    for _ in range(steps):
        lam = np.zeros((n, B), np.float32)
        lam[n_P:] = rng.normal(0.0, 3.0, (n - n_P, B))
        got = _sweep(cp, sweeper, lam, live)
        for b in range(B):
            chk = np.where(live[:, b], lam[:, b], 0.0).astype(np.float32)
            want = cpu[b].patched(chk) if patched else cpu[b].plain(chk)
            on = nodes[live[nodes, b]]
            np.testing.assert_allclose(
                got[on, b],
                np.minimum(want[on], max_out),
                rtol=0,
                atol=tol,
                err_msg=f"{name}, lane {b}",
            )
            off = nodes[~live[nodes, b]]
            assert (got[off, b] == 20.0).all(), f"{name}: an inactive wire written"
            moved += on.size
    assert moved, f"{name}: nothing compared"


def _idle_tables(g: Any) -> dict[str, npt.NDArray[Any]]:
    """The soft tables of a graph with no twin: every edge hard."""
    out = {}
    for k, size in (("c", g.common_mech.size), ("x", g.member_mechs.size)):
        out[f"p1{k}"] = np.zeros(size, np.float32)
        out[f"ptr{k}"] = np.zeros(size + 1, np.int32)
        out[f"col{k}"] = np.zeros(0, np.int32)
    return out


def test_the_plain_sweep_is_the_c_sweep_on_a_memory_structured_dem(
    backend: Any,
) -> None:
    from decode_contexts import steane_dem

    _against_c(backend, "steane", factor_graph(steane_dem()), seed=1)


@pytest.mark.parametrize("seed", range(4))
def test_the_plain_sweep_is_the_c_sweep_on_the_general_ladder(
    backend: Any, seed: int
) -> None:
    """Commons, dummies, degenerate copies, one-round and memberless wires."""
    rng = np.random.default_rng(100 + seed)
    g = factor_graph(general_dem(general_wires(rng, 10)))
    assert g.copy_of.size and (np.diff(g.member_mech_ptr) > 1).any()
    _against_c(backend, f"general {seed}", g, seed=seed)


def test_the_patched_sweep_is_the_c_sweep_on_steane(backend: Any) -> None:
    """Every pair of the Steane memory, on locations, over four flooding steps."""
    from decode_contexts import steane_dem

    g = factor_graph(steane_dem(), CORRELATION)
    _against_c(backend, "steane patched", g, seed=2, steps=4)


@pytest.mark.parametrize("seed", range(4))
def test_the_patched_sweep_is_the_c_sweep_on_location_wires(
    backend: Any, seed: int
) -> None:
    """Pre cells, cut cells, dummies, memberless one-round wires."""
    rng = np.random.default_rng(200 + seed)
    g = factor_graph(location_dem(*location_wires(rng, 8)), CORRELATION)
    _against_c(backend, f"location {seed}", g, seed=seed, steps=4)


@pytest.mark.parametrize("seed", range(2))
def test_with_no_soft_edge_the_soft_kernels_sweep_as_the_hard_ones(
    backend: Any, seed: int
) -> None:
    rng = np.random.default_rng(300 + seed)
    g = factor_graph(general_dem(general_wires(rng, 10)))
    _against_c(backend, f"soft idle {seed}", g, seed=seed, soft_idle=True)
    g = factor_graph(location_dem(*location_wires(rng, 8)), CORRELATION)
    _against_c(
        backend, f"soft idle patched {seed}", g, seed=seed, steps=3, soft_idle=True
    )


def test_the_soft_sweep_is_the_exact_merge_of_each_wire(backend: Any) -> None:
    """
    Soft commons, plain members and dummy edges, blocked where an earlier twin
    of their Pauli is live, on six random DEMs.
    """
    n_soft = sum(_soft_against_exact(backend, seed) for seed in range(6))
    assert n_soft > 20, f"{n_soft} soft edges swept: nearly vacuous"


def _soft_against_exact(cp: Any, seed: int) -> int:
    """One twinned DEM's soft sweep against `exact_soft_wire`; the soft count."""
    from alg_decoder.gpu.kernels.sweep import LadderSweepGpu
    from alg_decoder.loss.soft_merge import GAUGE, soft_plan, soft_tables

    rng = np.random.default_rng(seed)
    g = factor_graph(twinned_dem(rng))
    plan = soft_plan(g, g.twin_pairs)
    n, n_P, B = g.num_mech, g.num_mech_pauli, 4
    nodes, col_wire = _columns(g)
    wa = rng.random((g.num_wires, B)) < 0.7
    wa[:, 0] = True
    live = np.zeros((n, B), dtype=bool)
    live[n_P:] = wa[col_wire[n_P:]]
    sweeper = LadderSweepGpu(g, bw=2, max_out=MAX_OUT, frozen_thr=FROZEN_THR)
    sweeper.enable_soft(soft_tables(plan, g))
    sweeper.set_active(wa, B)
    lam = np.zeros((n, B), np.float32)
    lam[n_P:] = rng.normal(0.0, 2.5, (n - n_P, B))
    got = _sweep(cp, sweeper, lam, live)
    first = plan.first_live(live[n_P:].T)
    p1 = 1.0 / (1.0 + np.exp(np.asarray(g.channel_llr_base, np.float64)[plan.pauli]))
    tol = TOL["host" if isinstance(cp.zeros(1), np.ndarray) else "cuda"]
    n_soft = 0
    for b in range(B):
        soft = {}
        for r, k in enumerate(first[b].tolist()):
            if k < plan.twin.shape[1] and plan.kind[r, k] != GAUGE:
                soft[int(plan.twin[r, k])] = float(np.float32(p1[r]))
        for w in np.flatnonzero(wa[:, b]):
            want = exact_soft_wire(g, int(w), lam[:, b].astype(np.float64), soft)
            for c, v in want.items():
                diff = abs(got[c, b] - np.clip(v, -LLR_MAX, MAX_OUT))
                assert diff < tol, (seed, b, c, diff)
                n_soft += c in soft
    # an inactive wire's columns are untouched
    assert (got[nodes][~live[nodes]] == 20.0).all()
    return n_soft


def test_the_soft_and_patched_sweep_is_the_exact_merge_off_the_pairs(
    backend: Any,
) -> None:
    """
    The composed soft and patch module on twinned location wires with pairs.

    A lost wire in no pair of two lost wires has no patch to read, so its soft
    sweep is the exact merge as without patches.
    """
    n_soft = sum(_soft_patched_against_exact(backend, seed) for seed in range(6))
    assert n_soft > 20, f"{n_soft} soft edges swept: nearly vacuous"


def _twinned_location_dem(rng: np.random.Generator, n_wire: int = 6) -> Any:
    """
    Small location-built wires, a correlated pair per two wires, and an H and L
    that make some loss mechanisms twins of the 4 Pauli mechanisms.
    """
    k = itertools.count()
    wires = []
    for _ in range(n_wire):
        rounds = []
        for i in range(int(rng.integers(1, 3))):
            cells = []
            for _ in range(int(rng.integers(1, 3))):
                priors = list(rng.uniform(1e-3, 1e-2, int(rng.integers(1, 3))))
                n_edge = int(rng.integers(0, 3))
                member = tuple(
                    (f"m{next(k)}", float(rng.uniform(0.2, 0.9))) for _ in range(n_edge)
                )
                cells.append(Cell(priors, member))
            commons = [] if i == 0 else [(f"c{next(k)}", float(rng.uniform(0.2, 0.8)))]
            rounds.append(LocRound(cells, commons))
        wires.append(LocWire(rounds))
    n_loc = [len(w.locations()) for w in wires]
    pairs = []
    for _ in range(n_wire // 2):
        a, c = (int(x) for x in rng.choice(n_wire, 2, replace=False))
        p = tuple(float(x) for x in rng.uniform(1e-3, 1e-2, 3))
        pairs.append(
            (a, int(rng.integers(n_loc[a])), c, int(rng.integers(n_loc[c])), p)
        )
    n_P = 4
    dem = location_dem(wires, pairs, n_P=n_P)
    n, n_det = dem.num_mech, 24
    H = np.zeros((n_det, n), np.uint8)
    L = np.zeros((2, n), np.uint8)
    seen: set[bytes] = set()
    for j in range(n):
        while True:
            col = rng.integers(0, 2, n_det).astype(np.uint8)
            if col.any() and col.tobytes() not in seen:
                seen.add(col.tobytes())
                H[:, j] = col
                break
    for c in rng.choice(np.arange(n_P, n), size=min(n - n_P, 3 * n_P), replace=False):
        j = int(rng.integers(n_P))
        H[:, c], L[:, c] = H[:, j], L[:, j]
    return dataclasses.replace(
        dem,
        num_detectors=n_det,
        num_observables=2,
        H_csr=sp.csr_matrix(H),
        L_csr=sp.csr_matrix(L),
    )


def _soft_patched_against_exact(cp: Any, seed: int) -> int:
    """
    One twinned location DEM's composed sweep against `exact_soft_wire` on
    the lost wires in no pair of two lost wires; the soft count.
    """
    from alg_decoder.gpu.kernels.sweep import LadderSweepGpu
    from alg_decoder.loss.soft_merge import GAUGE, soft_plan, soft_tables

    rng = np.random.default_rng(400 + seed)
    g = factor_graph(_twinned_location_dem(rng), CORRELATION)
    assert g.corr is not None and g.corr.num_pairs and g.twin_pairs.size
    plan = soft_plan(g, g.twin_pairs)
    n, n_P, B = g.num_mech, g.num_mech_pauli, 8
    nodes, col_wire = _columns(g)
    wa = rng.random((g.num_wires, B)) < 0.5
    wa[:, 0] = True
    live = np.zeros((n, B), dtype=bool)
    live[n_P:] = wa[col_wire[n_P:]] & (col_wire[n_P:] >= 0)[:, None]
    sweeper = LadderSweepGpu(g, bw=2, max_out=MAX_OUT, frozen_thr=FROZEN_THR)
    sweeper.enable_soft(soft_tables(plan, g))
    sweeper.set_active(wa, B)
    assert sweeper.mechanisms == ("soft", "patch")
    lam = np.zeros((n, B), np.float32)
    lam[n_P:] = rng.normal(0.0, 2.5, (n - n_P, B))
    got = _sweep(cp, sweeper, lam, live)
    first = plan.first_live(live[n_P:].T)
    p1 = 1.0 / (1.0 + np.exp(np.asarray(g.channel_llr_base, np.float64)[plan.pauli]))
    tol = TOL["host" if isinstance(cp.zeros(1), np.ndarray) else "cuda"]
    pair_wires = np.asarray(g.corr.wire)
    n_soft = 0
    for b in range(B):
        soft = {}
        for r, k in enumerate(first[b].tolist()):
            if k < plan.twin.shape[1] and plan.kind[r, k] != GAUGE:
                soft[int(plan.twin[r, k])] = float(np.float32(p1[r]))
        act = wa[pair_wires[:, 0], b] & wa[pair_wires[:, 1], b]
        paired = set(pair_wires[act].ravel().tolist())
        for w in np.flatnonzero(wa[:, b]):
            if int(w) in paired:
                continue
            want = exact_soft_wire(g, int(w), lam[:, b].astype(np.float64), soft)
            for c, v in want.items():
                diff = abs(got[c, b] - np.clip(v, -LLR_MAX, MAX_OUT))
                assert diff < tol, (seed, b, c, diff)
                n_soft += c in soft
    assert (got[nodes][~live[nodes]] == 20.0).all()
    return n_soft


def _float64_sweep() -> types.ModuleType:
    """
    The CPU kernels' float64 sweep (`cpu/kernels/test_ladder_sweep_graph.py`:
    `_reference`, its DEMs `_dem` and `WIRES`), which includes no kernel header.
    """
    path = Path(__file__).parents[2] / "cpu" / "kernels" / "test_ladder_sweep_graph.py"
    spec = importlib.util.spec_from_file_location("ladder_sweep_float64", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_sweep_clips_as_the_equations_in_float64(backend: Any) -> None:
    """
    Against the float64 equations, the sweep clips its input at +-LLR_MAX and
    writes within [-LLR_MAX, MAX_OUT].

    The C sweep shares `ladder_rules.h`, so only this test sees a change to the clip.
    """
    from alg_decoder.gpu.kernels.sweep import LadderSweepGpu

    ref = _float64_sweep()
    g = factor_graph(ref._dem(ref.WIRES))
    n, n_P, B = g.num_mech, g.num_mech_pauli, 4
    nodes, _ = _columns(g)
    live = np.zeros((n, B), dtype=bool)
    live[n_P:] = True
    sweeper = LadderSweepGpu(g, bw=2, max_out=MAX_OUT, frozen_thr=FROZEN_THR)
    sweeper.set_active(np.ones((g.num_wires, B), dtype=bool), B)
    rng = np.random.default_rng(0)
    lam = np.zeros((n, B), np.float32)
    lam[n_P:] = rng.uniform(-40.0, 40.0, (n - n_P, B))
    got = _sweep(backend, sweeper, lam, live)
    tol = TOL["host" if isinstance(backend.zeros(1), np.ndarray) else "cuda"]
    clipped = moved = 0
    for b in range(B):
        chk = lam[:, b].astype(np.float64)
        want = ref._reference(g, np.clip(chk, -LLR_MAX, LLR_MAX))
        unclipped_in = ref._reference(g, chk)
        cols = sorted(want)
        assert cols == nodes.tolist()
        expect = np.minimum([want[c] for c in cols], MAX_OUT)
        np.testing.assert_allclose(
            got[cols, b], expect, rtol=0, atol=tol, err_msg=f"lane {b}"
        )
        clipped += int(((expect == MAX_OUT) | (expect == -LLR_MAX)).sum())
        other = np.minimum([unclipped_in[c] for c in cols], MAX_OUT)
        moved += int((np.abs(other - expect) > 100 * tol).sum())
    # the output clamp and the input clip each decide some columns
    assert clipped >= 3 and moved >= 3, (clipped, moved)


def test_cpu_sweep_runs_and_is_deterministic() -> None:
    """
    The CPU sweep is deterministic on the r04 DEM's graph and writes the loss block.
    """
    from decode_contexts import r04_dem

    g = factor_graph(r04_dem())
    rng = np.random.default_rng(1)
    lam_chk = np.zeros(g.num_mech, dtype=np.float32)
    lam_chk[g.num_mech_pauli :] = rng.normal(0.0, 1.5, g.num_mech - g.num_mech_pauli)
    base = np.asarray(g.channel_llr_base, dtype=np.float32)
    a = GraphSweeps(g).plain(lam_chk, base)
    b = GraphSweeps(g).plain(lam_chk, base)
    np.testing.assert_array_equal(a, b)
    assert np.all(np.isfinite(a))
    assert not np.array_equal(a[g.num_mech_pauli :], base[g.num_mech_pauli :])
