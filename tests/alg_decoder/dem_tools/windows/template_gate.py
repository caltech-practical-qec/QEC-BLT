"""
The streaming gate: every window of a long circuit's plan is its mapped
template window, shifted (`assert_matches_template`), down to the masks the
decoder computes from one loss pattern (`alg_decoder.window.window_masks`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from alg_decoder.dem_tools.windows.plan import WindowPlan
    from alg_decoder.dem_tools.windows.stream import TemplateMap


def _check_committed_support(
    plan_R: WindowPlan,
    plan_T: WindowPlan,
    i: int,
    t: int,
    perm: npt.NDArray[np.intp],
    sd: int,
    where: str,
) -> None:
    """
    Check each mechanism window `i` commits reaches the rows and observables
    of its template mechanism, shifted: the handover reaches past the window.
    """
    gR, gT = plan_R.graphs[i], plan_T.graphs[t]
    HR, HT = plan_R.ctx.H_csr.tocsc(), plan_T.ctx.H_csr.tocsc()
    LR, LT = plan_R.ctx.L_csr.tocsc(), plan_T.ctx.L_csr.tocsc()
    inv = np.empty_like(perm)
    inv[perm] = np.arange(perm.size)
    for jr in np.searchsorted(gR.mechs, gR.commit_mechs):
        cr, ct = int(gR.mechs[jr]), int(gT.mechs[inv[jr]])
        hr = HR.indices[HR.indptr[cr] : HR.indptr[cr + 1]]
        ht = HT.indices[HT.indptr[ct] : HT.indptr[ct + 1]]
        if not np.array_equal(np.sort(hr), np.sort(ht) + sd):
            raise ValueError(
                f"{where}: committed mechanism {cr} reaches different rows"
            )
        lr = LR.indices[LR.indptr[cr] : LR.indptr[cr + 1]]
        lt = LT.indices[LT.indptr[ct] : LT.indptr[ct + 1]]
        if not np.array_equal(np.sort(lr), np.sort(lt)):
            raise ValueError(
                f"{where}: committed mechanism {cr} flips other observables"
            )


def assert_matches_template(
    plan_R: WindowPlan, plan_T: WindowPlan, tmap: TemplateMap, *, seed: int = 0
) -> None:
    """
    Check that every window of `plan_R` is its mapped template window, under
    the shift.

    Per window: rows are the template's plus the detector shift; the graph
    matches up to a mechanism permutation (`kinds.assert_same_kind`); every
    field in `kinds.MEAS_KEYED_FIELDS` is the template's plus the measurement
    shift; random loss patterns, gathered as a decode gathers them, give
    identical masks; and each committed mechanism's full H and L supports agree.

    Args:
        plan_R: The window plan of the long circuit's own DEM.
        plan_T: The template's window plan.
        tmap: Which template window each of `plan_R`'s windows maps to.
        seed: Seed of the random loss patterns.

    Raises:
        ValueError: At the first window that differs from its template window,
            naming what differs.

    """
    from alg_decoder.dem_tools.windows.kinds import (
        MEAS_KEYED_FIELDS,
        assert_same_kind,
        match_columns,
    )
    from alg_decoder.dem_tools.windows.plan import WindowStep
    from alg_decoder.dem_tools.windows.stream import shifts, window_starts
    from alg_decoder.window import window_masks

    eR, eT = window_starts(plan_R), window_starts(plan_T)
    nR = len(plan_R.graphs)
    lost_R = np.random.default_rng(seed).random((4, plan_R.ctx.num_measurements)) < 0.02
    lost_R[0] = True  # every flag: a mask a 2% draw misses still differs here
    for i, gR in enumerate(plan_R.graphs):
        t = tmap.template_window(i, nR)
        gT, cR, cT = plan_T.graphs[t], plan_R.window_ctxs[i], plan_T.window_ctxs[t]
        sd, sm = shifts(eR, i, eT, t)
        where = f"window {i} (template {t}, shift {sd} det / {sm} meas)"
        if not np.array_equal(gR.rows, gT.rows + sd):
            raise ValueError(f"{where}: rows are not the template's shifted")
        perm = match_columns(gT, cT, gR, cR)
        if perm is None:
            raise ValueError(f"{where}: no mechanism permutation matches the template")
        assert_same_kind(gT, cT, gR, cR, perm)
        # `mech_meas` is per loss mechanism, so read through the permutation
        # (the masks below see it only through four random draws)
        n_pauli = int(cT.num_mech_pauli)
        own_loss = perm[n_pauli:] - n_pauli
        for f in MEAS_KEYED_FIELDS:
            got = np.asarray(getattr(cR, f))
            if f == "mech_meas":
                got = got[own_loss]
            if not np.array_equal(got, np.asarray(getattr(cT, f)) + sm):
                raise ValueError(f"{where}: {f} is not the template's shifted")
        # the flags the window reads: the masks below compare them only
        # through one random draw
        if not np.array_equal(plan_R.loss_visible(i), plan_T.loss_visible(t) + sm):
            raise ValueError(f"{where}: it reads other loss flags than the template's")
        own, via = WindowStep(i, i, 0, 0), WindowStep(i, t, sd, sm)
        mR = window_masks(plan_R, i, plan_R.gather_loss(own, lost_R), blend_alpha=1.0)
        mT = window_masks(plan_T, t, plan_T.gather_loss(via, lost_R), blend_alpha=1.0)
        # frozen mechanisms sit at BIG_LLR, so equal priors free equal mechanisms
        if not np.array_equal(np.asarray(mR[0])[:, perm], np.asarray(mT[0])):
            raise ValueError(f"{where}: shifted loss masks give different priors")
        if not np.array_equal(np.asarray(mR[1]), np.asarray(mT[1])):
            raise ValueError(f"{where}: wire_active differs under the shift")
        _check_committed_support(plan_R, plan_T, i, t, perm, sd, where)
