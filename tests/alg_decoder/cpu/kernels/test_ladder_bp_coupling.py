"""
The C kernel's ladder BP loop (`checkserial_ladder_decode`, as
`bp._call_ladder_bp` calls it) against a float64 Python version of the same
loop, a few iterations on a hand-built graph.

Every `ladder_every` iterations the kernel hands the sweep the loss block's
extrinsic (belief less the ladder prior, clipped at LLR_MAX, zero on the Pauli
block), blends and damps the columns the sweep wrote, and adds each loss
column's change of prior to its belief; then one check-serial min-sum sweep in
the shot's seeded order and the convergence check. The sweep itself is the C
`ladder_sweep_all`; everything around it here is float64.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
import scipy.sparse as sp

#: float32 kernel against float64 over a few iterations
TOL = 1e-4
#: the extrinsic's clip (`checkserial_bp.c` LADDER_LLR_MAX) and the ladder
#: prior's (LAMBDA_CLIP)
LLR_MAX, LAMBDA_CLIP = 20.0, 1e4
#: the min-sum message of a check with no other edge (`rmin`'s start)
NO_EDGE = 1e15
N_P, N_DET = 6, 10
#: the normalization schedule of the five iterations
ALPHA = np.linspace(0.6, 0.95, 5).astype(np.float32)
#: the Pauli mechanism whose syndrome both loops stop on, at iteration 2 to 4
#: of the cases below
EXPLAINED = 4
CASES = pytest.mark.parametrize(
    ("blend", "every", "damping"),
    [(1.0, 1, 1.0), (1.0, 2, 1.0), (1.0, 1, 0.6), (0.7, 3, 0.8)],
)
SEEDS = pytest.mark.parametrize("seed", [1, 977])


def _dem() -> Any:
    """
    A small general DEM: two chains (three rounds and two) with commons and
    one one-round wire, each mechanism on two or three of ten detectors; the
    last detector is the parity of the first two.
    """
    from ladder_dems import Round, general_dem, plain

    wires = [
        [
            Round(0.4, [plain(0.3, "a"), plain(0.2, "b")]),
            Round(0.35, [plain(0.5, "c")], [("d", 0.5)]),
            Round(0.25, [plain(0.4, "e"), plain(0.3, "f")], [("g", 0.5)]),
        ],
        [Round(0.6, [plain(0.5, "h")]), Round(0.4, [plain(0.3, "i")], [("j", 0.5)])],
        [Round(1.0, [plain(0.3, "k"), plain(0.4, "l")])],
    ]
    probe = general_dem(wires, n_P=N_P)
    rng = np.random.default_rng(3)
    H = np.zeros((N_DET, probe.num_mech), np.uint8)
    for j in range(probe.num_mech):
        H[rng.choice(N_DET - 1, size=int(rng.integers(2, 4)), replace=False), j] = 1
    H[N_DET - 1] = (H[0] + H[1]) % 2
    L = (rng.random((1, probe.num_mech)) < 0.3).astype(np.uint8)
    return general_dem(wires, n_P=N_P, H=H, L=L)


def _xor32(state: int) -> int:
    """`checkserial_bp.c`'s xorshift32 step."""
    state ^= (state << 13) & 0xFFFFFFFF
    state ^= state >> 17
    state ^= (state << 5) & 0xFFFFFFFF
    return state


def _shuffle(order: list[int], state: int) -> int:
    """`checkserial_bp.c`'s Fisher-Yates shuffle, in place; the new state."""
    for i in range(len(order) - 1, 0, -1):
        state = _xor32(state)
        j = state % (i + 1)
        order[i], order[j] = order[j], order[i]
    return state


def _reference(
    v: dict[str, Any],
    det: npt.NDArray[np.uint8],
    cl: npt.NDArray[np.float32],
    alpha: npt.NDArray[np.float32],
    seed: int,
    *,
    blend: float,
    every: int,
    damping: float,
    clip: float = LLR_MAX,
) -> tuple[bool, int, npt.NDArray[np.float64]]:
    """
    The ladder BP loop in float64 on a shot's ladder view: `(converged,
    residual, posterior)` in the view's columns; `clip` bounds the extrinsic.
    """
    from alg_decoder.cpu.kernels.checkserial_bp import ladder_sweep
    from alg_decoder.cpu.views import sweep_scratch

    indptr, indices, nP = v["indptr"], v["indices"], v["n_P"]
    written = np.union1d(v["graph"][1]["common_mech"], v["graph"][1]["member_mechs"])
    static = v["static_loss_prior"].astype(np.float64)
    n_checks, n = len(indptr) - 1, len(cl)
    llr = cl.astype(np.float64)
    c2v = np.zeros(len(indices))
    prior = llr.copy()
    lam_lad = llr.copy()
    lam_lad[v["all_mechs"]] = v["all_llr"]
    order, state = list(range(n_checks)), seed & 0xFFFFFFFF or 42
    residual = n_checks
    for it in range(1, len(alpha) + 1):
        state = _shuffle(order, state)
        if (it - 1) % every == 0:
            lam_chk = np.zeros(n)
            lam_chk[nP:] = np.clip(llr[nP:] - prior[nP:], -clip, clip)
            lam_new = ladder_sweep(
                v["graph"],
                lam_chk.astype(np.float32),
                lam_lad.astype(np.float32),
                sweep_scratch(v),
            ).astype(np.float64)
            mixed = lam_new[written]
            if blend < 1.0:
                mixed = blend * mixed + (1.0 - blend) * static[written - nP]
            if damping < 1.0:
                mixed = damping * mixed + (1.0 - damping) * lam_lad[written]
            lam_new[written] = mixed
            lam_lad[nP:] = np.clip(lam_new[nP:], -LAMBDA_CLIP, LAMBDA_CLIP)
        llr[nP:] += lam_lad[nP:] - prior[nP:]
        prior[nP:] = lam_lad[nP:]
        for i in order:
            edges = np.arange(indptr[i], indptr[i + 1])
            cols = indices[edges]
            v2c = llr[cols] - c2v[edges]
            for k in range(len(edges)):
                rest = np.delete(v2c, k)
                mag = np.abs(rest).min() if len(rest) else NO_EDGE
                sign = (-1.0 if det[i] else 1.0) * np.prod(
                    np.where(rest < 0, -1.0, 1.0)
                )
                c2v[edges[k]] = sign * mag * float(alpha[it - 1])
                llr[cols[k]] = v2c[k] + c2v[edges[k]]
        hard = (llr < 0).astype(np.int64)
        parity = np.add.reduceat(hard[indices], indptr[:-1]) % 2
        residual = int((parity != det).sum())
        if residual == 0:
            return True, 0, llr
    return False, residual, llr


def _shot(
    seed: int,
) -> tuple[Any, Any, npt.NDArray[np.float32], npt.NDArray[np.uint8]]:
    """
    The hand DEM's factor graph, a ladder engine on it, a shot's channel LLRs
    and a syndrome no correction satisfies, both drawn from `seed`.
    """
    from legacy_specs import engine

    from alg_decoder.loss.graph import factor_graph

    g = factor_graph(_dem())
    eng = engine(
        g.H_csr,
        np.full(g.num_mech, 0.01),
        {"loss_mode": "ladder"},
        L=g.L_csr,
        ladder_ctx=g,
    )
    rng = np.random.default_rng(seed)
    channel = np.empty(g.num_mech, np.float32)
    channel[:N_P] = rng.uniform(1.0, 4.0, N_P)
    channel[N_P:] = rng.uniform(-1.0, 3.0, g.num_mech - N_P)
    channel[g.all_mech] = g.all_llr
    det = rng.integers(0, 2, N_DET).astype(np.uint8)
    det[N_DET - 1] = 1 - (det[0] ^ det[1])  # no correction satisfies it
    return g, eng, channel, det


def _kernel(
    eng: Any,
    view: dict[str, Any],
    det: npt.NDArray[np.uint8],
    channel: npt.NDArray[np.float32],
    seed: int,
    *,
    blend: float,
    every: int,
    damping: float,
) -> tuple[bool, int, npt.NDArray[np.float32]]:
    """The C ladder loop's `(converged, residual, posterior)` over `ALPHA`."""
    return eng._call_ladder_bp(
        det,
        channel,
        len(ALPHA),
        ALPHA,
        seed,
        view,
        blend_alpha=blend,
        ladder_every=every,
        loss_damping=damping,
    )


@CASES
@SEEDS
def test_a_few_ladder_iterations_are_the_loop_in_float64(
    blend: float,
    every: int,
    damping: float,
    seed: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from alg_decoder.cpu.bp import finite_prior
    from alg_decoder.cpu.kernels import checkserial_bp

    g, eng, channel, det = _shot(seed)
    view = eng.ladder_view(channel)
    assert view["n_mech"] == g.num_mech and view["wire_live"].size == g.num_wires
    kw: dict[str, Any] = dict(blend=blend, every=every, damping=damping)

    conv, res, got = _kernel(eng, view, det, channel, seed, **kw)
    cl = finite_prior(np.ascontiguousarray(channel[view["keep"]]))
    want = _reference(view, det, cl, ALPHA, seed, **kw)
    assert (conv, res) == want[:2] and not conv
    np.testing.assert_allclose(got[view["keep"]], want[2], rtol=TOL, atol=TOL)
    # the ladder took part: the same loop with a sweep that returns the
    # ladder's prior unchanged ends elsewhere
    monkeypatch.setattr(
        checkserial_bp, "ladder_sweep", lambda graph, chk, lad, scratch: lad
    )
    no_ladder = _reference(view, det, cl, ALPHA, seed, **kw)
    assert np.abs(want[2] - no_ladder[2]).max() > 0.1


@CASES
@SEEDS
def test_a_satisfiable_syndrome_stops_both_loops_at_the_same_iteration(
    blend: float, every: int, damping: float, seed: int
) -> None:
    """
    On one Pauli mechanism's syndrome the kernel converges with the float64
    loop's posterior; the loop stops before its last iteration.
    """
    from alg_decoder.cpu.bp import finite_prior

    g, eng, channel, _ = _shot(seed)
    H = sp.csr_matrix(g.H_csr).toarray()
    det = (H[:, EXPLAINED] % 2).astype(np.uint8)
    view = eng.ladder_view(channel)
    kw: dict[str, Any] = dict(blend=blend, every=every, damping=damping)

    conv, res, got = _kernel(eng, view, det, channel, seed, **kw)
    cl = finite_prior(np.ascontiguousarray(channel[view["keep"]]))
    want = _reference(view, det, cl, ALPHA, seed, **kw)
    assert (conv, res) == want[:2] == (True, 0)
    np.testing.assert_allclose(got[view["keep"]], want[2], rtol=TOL, atol=TOL)
    # the float64 loop has stopped within the first four iterations
    assert _reference(view, det, cl, ALPHA[:-1], seed, **kw)[0]


@pytest.mark.parametrize("seed", [2, 27])
def test_a_confident_shot_s_extrinsic_is_clipped_before_the_sweep(seed: int) -> None:
    """
    At channel LLRs forty times the other cases' the loss block's extrinsic
    passes LLR_MAX: the kernel's posterior is the loop's with the clip, and
    the loop without it ends elsewhere.
    """
    from alg_decoder.cpu.bp import finite_prior

    g, eng, channel, det = _shot(seed)
    live = np.setdiff1d(np.arange(N_P, g.num_mech), g.all_mech)
    channel[:N_P] *= 40.0
    channel[live] = np.abs(channel[live]) * 40.0
    view = eng.ladder_view(channel)
    kw: dict[str, Any] = dict(blend=1.0, every=1, damping=1.0)

    _, _, got = _kernel(eng, view, det, channel, seed, **kw)
    cl = finite_prior(np.ascontiguousarray(channel[view["keep"]]))
    want = _reference(view, det, cl, ALPHA, seed, **kw)
    np.testing.assert_allclose(got[view["keep"]], want[2], rtol=TOL, atol=TOL)
    unclipped = _reference(view, det, cl, ALPHA, seed, **kw, clip=np.inf)
    assert np.abs(want[2] - unclipped[2]).max() > 1.0


def test_the_graph_is_what_the_reference_reads() -> None:
    """The hand DEM's factor graph: every column live, the parity check dependent."""
    from alg_decoder.loss.graph import factor_graph

    g = factor_graph(_dem())
    H = sp.csr_matrix(g.H_csr).toarray()
    assert ((H[0] + H[1]) % 2 == H[N_DET - 1]).all()
    assert g.chain_wires.tolist() == [0, 1] and g.group_wires.tolist() == [2]
    assert len(g.common_mech) == 3
