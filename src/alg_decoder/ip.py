"""
The Gurobi integer program for shots BP failed, run by the `ip` stage.

The solve is the minimum-weight GF(2) MILP  min w.x  s.t.  H x - 2k = s, with x
binary and k an integer slack (k_ub = ceil(row_nnz/2)). The weights are per-shot
LLRs log((1-p)/p), so the objective matches the decoder's prior. A call opens
`sessions` license sessions and waits for one when all are held (`_make_env`).
Progress goes to this module's logger at INFO.
"""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Sequence
from typing import Any, Literal, overload

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

from alg_decoder import gurobi_lock

logger = logging.getLogger(__name__)

#: seconds `_make_env` waits for a license session other holders occupy
SESSION_WAIT_S = 7200.0
#: seconds it retries a start that failed for another reason
START_WAIT_S = 300.0
#: the pause between two attempts, drawn uniformly from this range (seconds)
RETRY_S = (10.0, 30.0)
#: what a start failure says when every session of the license is held
_HELD = ("too many sessions", "overage", "tokens currently in use")


def _make_env(
    threads: int = 8,
    *,
    session_wait_s: float = SESSION_WAIT_S,
    start_wait_s: float = START_WAIT_S,
    retry_s: tuple[float, float] = RETRY_S,
) -> Any:
    """
    Start a Gurobi env, waiting until a license session is free.

    A start refused because every session is held is retried, holding no
    session, for `session_wait_s`; any other start failure for `start_wait_s`;
    an expired license raises at once.

    Args:
        threads: Gurobi's `Threads` per solve.
        session_wait_s: seconds to wait for a held session before giving up.
        start_wait_s: seconds to retry another start failure.
        retry_s: the range (s) each randomized pause between attempts is
            drawn from.

    Returns:
        The started `gurobipy.Env`.

    Raises:
        gurobipy.GurobiError: If the license has expired.
        RuntimeError: If no session could be had within the bound.

    """
    import gurobipy as gp

    began = time.monotonic()
    has_waited = False
    while True:
        try:
            env = gp.Env(empty=True)
            env.setParam("OutputFlag", 0)
            env.setParam("Threads", int(threads))
            env.setParam("Heuristics", 0.5)
            env.setParam("Presolve", 2)
            env.start()
            return env
        except gp.GurobiError as e:
            text = str(e).lower()
            if "expired" in text:
                raise
            is_held = any(phrase in text for phrase in _HELD)
            bound = session_wait_s if is_held else start_wait_s
            if time.monotonic() - began >= bound:
                raise RuntimeError(
                    f"could not start a Gurobi session within {bound:.0f} s: {e}"
                ) from e
            if not has_waited:
                logger.warning(
                    f"[ip] no Gurobi session ({e}); retrying every "
                    f"{retry_s[0]:.0f} to {retry_s[1]:.0f} s for up to {bound:.0f} s"
                )
            has_waited = True
            time.sleep(random.uniform(*retry_s))


def _solve_one(
    env: Any,
    H_csr: Any,
    k_ub: npt.NDArray[np.float64],
    weights: npt.NDArray[np.float64],
    det_values: npt.ArrayLike,
    time_limit: float | None,
    bp_hint: npt.ArrayLike | None = None,
    forbid: npt.NDArray[np.bool_] | None = None,
    work_limit: float | None = None,
) -> tuple[npt.NDArray[np.uint8], bool, bool]:
    """
    Solve one shot's IP; return its correction (zero unless feasible), whether
    one was found, and whether it is proven optimal.
    """
    import gurobipy as gp
    from gurobipy import GRB

    m, n = H_csr.shape
    model = gp.Model("ip", env=env)
    model.Params.MIPFocus = 1
    if time_limit is not None:
        model.Params.TimeLimit = time_limit
    if work_limit is not None:
        # deterministic budget: unlike TimeLimit, independent of machine load
        model.Params.WorkLimit = work_limit
    syn_f = np.asarray(det_values, dtype=np.float64)
    # `forbid` bool `[n]`: mechanisms impossible for this shot, pinned to 0
    e_ub: float | npt.NDArray[np.float64] = (
        1.0 if forbid is None else np.where(forbid, 0.0, 1.0)
    )
    e = model.addMVar(n, vtype=GRB.BINARY, obj=weights, ub=e_ub, name="e")
    k = model.addMVar(m, vtype=GRB.INTEGER, lb=0.0, ub=k_ub, name="k")
    model.addConstr(H_csr @ e - 2 * k == syn_f)
    if bp_hint is not None:
        # MIP start from BP's hard decision; Gurobi repairs or drops an
        # infeasible start
        hint = np.asarray(bp_hint, dtype=np.float64)
        if forbid is not None:
            hint = np.where(forbid, 0.0, hint)
        # gurobipy's stubs type MVar.Start as float; an MVar's takes an array
        e.Start = hint  # type: ignore[assignment]
        k.Start = np.clip(np.round((H_csr @ hint - syn_f) / 2.0), 0.0, k_ub)
    model.optimize()
    feasible = model.SolCount > 0
    # a time-limited solve returns its best incumbent, not a proven optimum
    optimal = model.Status == GRB.OPTIMAL
    corr = np.zeros(n, dtype=np.uint8)
    if feasible:
        corr = np.round(e.X).astype(np.uint8)
        parity = np.asarray(H_csr @ corr.astype(np.int64)).ravel() % 2
        if not np.array_equal(parity, np.asarray(det_values, dtype=np.int64) % 2):
            feasible, optimal = False, False
            corr = np.zeros(n, dtype=np.uint8)
    model.dispose()
    return corr, bool(feasible), bool(optimal)


_U8 = npt.NDArray[np.uint8]
_Bool = npt.NDArray[np.bool_]


@overload
def ip_rescue(
    H: Any,
    det_values: npt.NDArray[np.uint8],
    per_shot_priors: npt.NDArray[np.float64],
    *,
    hints: Sequence[npt.ArrayLike | None] | None = None,
    time_limit: float = 600.0,
    threads: int | None = None,
    work_limit: float | None = None,
    sessions: int = 2,
    concurrency: int | None = None,
    progress_every: int = 25,
    return_optimal: Literal[False] = False,
) -> tuple[_U8, _Bool]: ...


@overload
def ip_rescue(
    H: Any,
    det_values: npt.NDArray[np.uint8],
    per_shot_priors: npt.NDArray[np.float64],
    *,
    hints: Sequence[npt.ArrayLike | None] | None = None,
    time_limit: float = 600.0,
    threads: int | None = None,
    work_limit: float | None = None,
    sessions: int = 2,
    concurrency: int | None = None,
    progress_every: int = 25,
    return_optimal: Literal[True],
) -> tuple[_U8, _Bool, _Bool]: ...


def ip_rescue(
    H: Any,
    det_values: npt.NDArray[np.uint8],
    per_shot_priors: npt.NDArray[np.float64],
    *,
    hints: Sequence[npt.ArrayLike | None] | None = None,
    time_limit: float = 600.0,
    threads: int | None = None,
    work_limit: float | None = None,
    sessions: int = 2,
    concurrency: int | None = None,
    progress_every: int = 25,
    return_optimal: bool = False,
) -> tuple[_U8, _Bool] | tuple[_U8, _Bool, _Bool]:
    """
    IP-solve each failed shot, many independent solves at once per Gurobi Env.

    The call holds the machine's Gurobi turn (`gurobi_lock.gurobi_turn`). A
    prior of exactly 0 pins its variable to 0 (frozen loss mechanisms).

    Args:
        H: `[n_det, n_mech]` the DEM check matrix, sparse or dense.
        det_values: uint8 `[n_fail, n_det]` the failed shots' detector values.
        per_shot_priors: float64 `[n_fail, n_mech]` the priors BP decoded with.
        hints: per shot, a 0/1 `[n_mech]` warm start or None; None: none.
        time_limit: seconds per solve.
        threads: threads per solve; None: 4.
        work_limit: Gurobi's deterministic work budget per solve; None: none.
        sessions: license sessions opened (each serves up to 100 threads).
        concurrency: solves at once; None: the cores, leaving a few free.
        progress_every: log progress every this many solves.
        return_optimal: also return which solves are proven optimal.

    Returns:
        `(corrections, ok[, optimal])`: uint8 `[n_fail, n_mech]`; bool `[n_fail]`,
        True where a solution matching the detectors was found; bool `[n_fail]`,
        True where the solve proved it minimum-weight.

    Raises:
        RuntimeError: If no Gurobi session could be had.

    """
    import os
    import threading
    from concurrent.futures import ThreadPoolExecutor

    H_csr = sp.csr_matrix(H).astype(np.float64)
    k_ub = np.ceil(np.diff(H_csr.indptr) / 2.0).astype(np.float64)
    eps = 1e-12
    F = det_values.shape[0]
    sessions = max(1, min(int(sessions), F))
    ncpu = os.cpu_count() or 8
    if threads is None:
        # fewer threads let more solves time out, and a timed-out incumbent
        # depends on scheduling
        threads = 4
    threads = max(1, int(threads))
    if concurrency is None:
        concurrency = max(sessions, (ncpu - 4) // threads)
    # License ceiling: 100 threads per session.
    concurrency = max(1, min(int(concurrency), F, sessions * (100 // threads)))

    corrs = np.zeros((F, H_csr.shape[1]), dtype=np.uint8)
    ok = np.zeros(F, dtype=bool)
    opt = np.zeros(F, dtype=bool)
    done = [0]
    lock = threading.Lock()
    had_forbid = np.zeros(F, dtype=bool)

    def _solve(env: Any, i: int) -> None:
        raw = np.asarray(per_shot_priors[i], dtype=np.float64)
        forbid = raw <= 0.0
        had_forbid[i] = forbid.any()
        p = np.clip(raw, eps, 1 - eps)
        weights = np.log((1.0 - p) / p)
        corrs[i], ok[i], opt[i] = _solve_one(
            env,
            H_csr,
            k_ub,
            weights,
            det_values[i],
            time_limit,
            bp_hint=None if hints is None else hints[i],
            forbid=forbid if had_forbid[i] else None,
            work_limit=work_limit,
        )
        with lock:
            done[0] += 1
            if done[0] % progress_every == 0:
                logger.info(f"[ip] {done[0]}/{F} solved")

    with gurobi_lock.gurobi_turn():
        envs: list[Any] = []
        try:
            envs.extend(_make_env(threads) for _ in range(sessions))
            logger.info(
                f"[ip] {F} shots: {concurrency} concurrent solves x {threads} "
                f"threads over {sessions} session(s)"
            )
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                list(pool.map(lambda i: _solve(envs[i % sessions], i), range(F)))
        finally:
            for e in envs:
                e.dispose()
    n_incumbent = int(ok.sum() - (ok & opt).sum())
    if n_incumbent:
        logger.info(
            f"[ip] {n_incumbent}/{int(ok.sum())} rescues are time-limited "
            f"incumbents (det_values-consistent best-found, not proven optima): "
            f"expected; noted because it makes time_limit and "
            f"threads-per-solve affect results, not just wall time."
        )
    else:
        logger.info(f"[ip] all {int(ok.sum())} rescues proven optimal")
    n_unsolved_forbid = int((had_forbid & ~ok).sum())
    if n_unsolved_forbid:
        # infeasible would mean a DEM or masking bug: do not allow the mechanism
        logger.warning(
            f"[ip] WARNING {n_unsolved_forbid} shot(s) with impossible mechanisms "
            f"forbidden found no solution consistent with the detector values; if "
            f"infeasible, the DEM or the loss mask is wrong for them"
        )
    return (corrs, ok, opt) if return_optimal else (corrs, ok)
