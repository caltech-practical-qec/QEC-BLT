/*
 * patch.h -- the correlation patch factor: correlated two-atom loss (II_ERROR) between
 * two wires' ladders.
 *
 * ## The factor
 *
 * A correlated gate g between wires A and C carries a per-atom I_ERROR (hazards pA, pC)
 * and an II_ERROR (p3) that fires unless both atoms are already lost. Relative to the
 * independent per-wire model the DEMs encode, the joint is that model times one
 * pairwise factor per gate, on each wire's position RELATIVE TO g:
 *
 *     state 0  lost before g        state 1  lost at g        state 2  after g
 *
 *                 C before              C at                          C after
 *     A before    1                     (pC + (1-pC) p3) / pC          1 - p3
 *     A at        (pA + (1-pA) p3)/pA   (pA pC + (1-pA pC) p3)/(pA pC)  1 - p3
 *     A after     1 - p3                1 - p3                          1 - p3
 *
 * (the DEM tools build the table, `DemContext.corr_logF`.) Only a patch whose two wires are
 * BOTH lost matters: a wire reported not lost is in state 2 with certainty, where the
 * factor is constant.
 *
 * ## How it meets the ladder
 *
 * The factor graph's rounds are split first (`loss/correlation.py`) so that every patch
 * endpoint's cell -- g is always the FIRST location of its cell -- is a round ("rung")
 * of its own, j_g. The endpoint's position is then a three-state variable pi_g (0 before,
 * 1 in g's cell, 2 after) that is an extra argument of rung j_g's temporal factor
 * F(t_{j+1}, t_j, r_j): b <=> lost before (t_j = -1), c <=> lost in rung j (r_j = -1), n
 * <=> not yet (t_{j+1} = +1). On rung 0 (a wire's first round, e.g. its pre cell) the
 * factor is the chain's init factor F(t_1), lost in rung 0 or not, and b is impossible.
 * pi_g has two neighbors, that factor and the patch, so the ladder stays a tree; several
 * endpoints on one rung are each a function of the same configuration, so their weights
 * add. The patch table the kernel reads is over (b, c, n): the share of g's cell that is
 * g itself is summed into it when the plan is built (a leaf only the patch sees), so
 * nothing here needs it.
 *
 * The patch's message rho into pi_g passes into the temporal factor, whose three allowed
 * configurations get log weights
 *
 *     lost in rung j      log P_j + rho(c)
 *     lost before rung j  rho(b)
 *     not lost by j       0
 *
 * and the chain runs with those weights (ptemp_* below; for an unpatched rung they are
 * logP and 0, the ordinary temporal factor). The message back from that factor to pi_g
 * is read off the same factor from its three other incoming messages
 * (patch_chain_out). Unpatched ladders run the plain chain.
 *
 * A lost one-round wire is the same with its time-ordered LOCATIONS as the cells
 * ("atoms"): its exclusion's priors become the location model -- each location its
 * share of the wire's loss, a member the sum over its locations (one or several: a loss
 * at either enables it) of share times q, the probability a loss there fires it, every
 * other location and every unfired loss "empty". A wire with no member keeps that
 * location variable for its patches alone.
 *
 * ## Addressing
 *
 * Both sweeps (ladder_sweep_patched.c, gpu/kernels/cuda/sweep.cuh) index every CSR
 * here by the factor graph's wire: lad_ep_* the chain ends of a wire (the rung its round
 * within the wire), anc_ep_* / anc_atom_* the atom ends and atoms of a one-round wire,
 * anc_atom_q each atom's q.
 *
 * ## Schedule
 *
 * Flooding, once per ladder sweep: patch_update() turns the extrinsics the previous
 * sweep left into this sweep's messages, the sweep consumes them and writes new
 * extrinsics. The first sweep after patch_reset() runs with neutral messages.
 *
 * Everything here is reached only through a non-NULL PatchGraph, so a decode without
 * patches executes none of it.
 *
 * ## One source for both backends
 *
 * gpu/kernels/cuda/sweep.cuh includes this file with PATCH_FN defined as a device
 * function. The per-shot arrays (active, msg, ext) are addressed through `st`: 1
 * on the CPU, where a PatchGraph is one shot's, and the batch width on the GPU,
 * where the kernel points them at its lane of an (n, B) buffer.
 */
#ifndef KERNELS_PATCH_H
#define KERNELS_PATCH_H

#ifndef PATCH_FN
#include <math.h>
#define PATCH_FN static inline
#endif

/* the message rules: the patch's factors' equations are there, this file walks the graph */
#include "ladder_rules.h"

/* A value the patches store or pass, as the backend keeps it: as it is, except under the GPU
 * sweep's fixed-point section (gpu/kernels/cuda/sweep.cuh, SWEEP_QUANT), which defines it to
 * round to its word before including this file (ladder_rules.h's hook, the same word). */
#ifndef PATCH_Q
#define PATCH_Q(x) (x)
/* acc += x (acc -= x), rounded under the hook */
#define PATCH_ADD(acc, x) ((acc) += (x))
#define PATCH_SUB(acc, x) ((acc) -= (x))
#else
#define PATCH_ADD(acc, x) ((acc) = PATCH_Q((acc) + (x)))
#define PATCH_SUB(acc, x) ((acc) = PATCH_Q((acc) - (x)))
#endif

#define PATCH_NS       3      /* states per endpoint: before, in g's cell (data) or at g
                                 (ancilla), after */
#define MAX_ANC_ATOMS  32     /* locations on one one-round wire; loss/correlation.py checks */

typedef struct {
    int            n_patch;
    const float   *logF;           /* [n_patch * 9] log F~[sA * 3 + sC]; side 0 = A.
                                      F~: the cell shares summed in (corr_logF_cell) */
    const unsigned char *active;   /* [n_patch] per shot: both wires lost */
    /* chain endpoints, CSR by wire */
    const int     *lad_ep_ptr;     /* [n_wire + 1] */
    const int     *lad_ep_id;      /* [nnz] endpoint id = 2 * patch + side */
    const int     *lad_ep_rung;    /* [nnz] the rung j_g that is g's cell */
    /* atom endpoints, CSR by wire */
    const int     *anc_atom_ptr;   /* [n_wire + 1] */
    const float   *anc_atom_share; /* [n_atoms] share of the wire's loss */
    const int     *anc_atom_member;/* [n_atoms] member index within the round, or -1 */
    const int     *anc_ep_ptr;     /* [n_wire + 1] */
    const int     *anc_ep_id;      /* [nnz] */
    const int     *anc_ep_atom;    /* [nnz] atom index WITHIN the wire */
    /* state, per shot (mutable) */
    float         *msg;            /* [2 * n_patch * 3] factor -> endpoint, log, after = 0 */
    float         *ext;            /* [2 * n_patch * 3] endpoint -> factor, log, after = 0 */
    int           *have_ext;       /* [1] 0 until a sweep has written ext */
    int            st;             /* stride of active / msg / ext: 1 on the CPU */
    const float   *anc_atom_q;     /* [n_atoms] P(member fires | lost there) */
} PatchGraph;

/* per-shot addressing */
#define PG_ACT(pg, k)     ((pg)->active[(long)(k) * (pg)->st])
#define PG_MSG(pg, id, s) ((pg)->msg[((long)(id) * PATCH_NS + (s)) * (pg)->st])
#define PG_EXT(pg, id, s) ((pg)->ext[((long)(id) * PATCH_NS + (s)) * (pg)->st])

/* An extrinsic is scale-free: store it relative to its largest state, since any one
 * state may be impossible for this wire (-1e30) -- "after" at a wire's last location. */
PATCH_FN void patch_store_ext(const PatchGraph *pg, int id, float before, float at,
                              float after)
{
    float m = before > at ? before : at;
    if (after > m) m = after;
    PG_EXT(pg, id, 0) = PATCH_Q(before - m);
    PG_EXT(pg, id, 1) = PATCH_Q(at - m);
    PG_EXT(pg, id, 2) = PATCH_Q(after - m);
}

/* Factor -> endpoint messages of patch k, from the other endpoint's extrinsic. */
PATCH_FN void patch_update_one(const PatchGraph *pg, int k, int have_ext)
{
    const int i0 = 2 * k, i1 = 2 * k + 1;
    if (!PG_ACT(pg, k) || !have_ext) {
        for (int s = 0; s < PATCH_NS; s++) { PG_MSG(pg, i0, s) = 0.0f; PG_MSG(pg, i1, s) = 0.0f; }
        return;
    }
    const float *F = pg->logF + 9 * k;
    float m0[PATCH_NS], m1[PATCH_NS];
    for (int s = 0; s < PATCH_NS; s++) {
        /* to side 0, state s: F[s][t] with side 1's extrinsic */
        m0[s] = corr_to_endpoint(PATCH_Q(F[s * 3 + 0]), PATCH_Q(F[s * 3 + 1]),
                                 PATCH_Q(F[s * 3 + 2]),
                                 PG_EXT(pg, i1, 0), PG_EXT(pg, i1, 1), PG_EXT(pg, i1, 2));
        /* to side 1, state s: F[t][s] with side 0's extrinsic */
        m1[s] = corr_to_endpoint(PATCH_Q(F[0 * 3 + s]), PATCH_Q(F[1 * 3 + s]),
                                 PATCH_Q(F[2 * 3 + s]),
                                 PG_EXT(pg, i0, 0), PG_EXT(pg, i0, 1), PG_EXT(pg, i0, 2));
    }
    /* "after" always has weight (1 - p3) times the partner's total, so it is finite */
    for (int s = 0; s < PATCH_NS; s++) {
        PG_MSG(pg, i0, s) = PATCH_Q(m0[s] - m0[2]);
        PG_MSG(pg, i1, s) = PATCH_Q(m1[s] - m1[2]);
    }
}

#ifndef PATCH_DEVICE_ONLY
static inline void patch_reset(const PatchGraph *pg)
{
    if (pg == NULL) return;
    for (int k = 0; k < 2 * pg->n_patch * PATCH_NS; k++) {
        pg->msg[k] = 0.0f;
        pg->ext[k] = 0.0f;
    }
    pg->have_ext[0] = 0;
}

static inline void patch_update(const PatchGraph *pg)
{
    if (pg == NULL) return;
    for (int k = 0; k < pg->n_patch; k++)
        patch_update_one(pg, k, pg->have_ext[0]);
}
#endif

/*
 * The patched temporal factors of ladder l, or 0 if no active patch touches it.
 *
 * wc[i] / wb[i] receive the log weights the patch messages put on rung i's "lost in rung
 * i" and "lost before rung i" configurations (0 on an unpatched rung): the sum over the
 * rung's endpoints. On rung 0 only wc counts (the init factor: never "lost before").
 */
PATCH_FN int patch_ladder_in(const PatchGraph *pg, int l, int Rl, float *wc, float *wb)
{
    const int e0 = pg->lad_ep_ptr[l], e1 = pg->lad_ep_ptr[l + 1];
    int any = 0;
    for (int j = e0; j < e1; j++)
        if (PG_ACT(pg, pg->lad_ep_id[j] >> 1)) { any = 1; break; }
    if (!any) return 0;
    for (int i = 0; i < Rl; i++) { wc[i] = 0.0f; wb[i] = 0.0f; }
    for (int j = e0; j < e1; j++) {
        const int id = pg->lad_ep_id[j];
        if (!PG_ACT(pg, id >> 1)) continue;
        const int r = pg->lad_ep_rung[j];
        PATCH_ADD(wb[r], PG_MSG(pg, id, 0));
        PATCH_ADD(wc[r], PG_MSG(pg, id, 1));
    }
    return 1;
}

/* The chain's message to r_i on a patched ladder (the unpatched sweep's message to r_i in
 * ladder_sweep.c, with the weighted factors). */
PATCH_FN float pchain_to_R(int i, int Rl, const float *evT, const float *fwd,
                           const float *bwd, const float *logP, const float *wc,
                           const float *wb, float evX_excl0)
{
    if (i == 0)      return fwd[1] + bwd[1] + (evT[1] - evX_excl0);
    if (i < Rl - 1)  return ptemp_to_R(evT[i] + fwd[i], evT[i + 1] + bwd[i + 1],
                                       logP[i] + wc[i], wb[i]);
    return plast_to_R(evT[Rl - 1] + fwd[Rl - 1], logP[Rl - 1] + wc[Rl - 1], wb[Rl - 1]);
}

/*
 * The messages from rung j_g's temporal factor to its position node pi_g, for wire l's
 * active endpoints: the factor's three configurations, each weighted by the factor's own
 * value and its three OTHER incoming messages -- the other endpoints' on the rung
 * included (wc / wb, as patch_ladder_in wrote them, minus this endpoint's own message;
 * NULL: none, one endpoint per rung). With lam_T, lam_T', lam_R the messages into the
 * factor from t_j, t_{j+1}, r_j, relative to all three at -1:
 *
 *     c (lost in rung j)   log P_j + lam_T
 *     b (lost before)      lam_R
 *     n (not yet)          lam_T' + lam_T + lam_R      (last rung: impossible)
 *
 * evT[i] + fwd[i] is the message into F_i from t_i, evT[i+1] + bwd[i+1] from t_{i+1},
 * evR[i] from r_i (its exclusion factor). Rung 0's factor is the init factor F(t_1):
 * c is log P_0, b impossible, n the message into it from t_1, which is evT[1] + bwd[1]
 * without the init factor's own term evT[1] carries (-(log P_0 + wc[0])).
 */
PATCH_FN void patch_chain_out(const PatchGraph *pg, int l, int Rl, const float *evT,
                              const float *fwd, const float *bwd, const float *evR,
                              const float *logP, const float *wc, const float *wb)
{
    const int e0 = pg->lad_ep_ptr[l], e1 = pg->lad_ep_ptr[l + 1];
    for (int j = e0; j < e1; j++) {
        const int id = pg->lad_ep_id[j];
        if (!PG_ACT(pg, id >> 1)) continue;
        const int r = pg->lad_ep_rung[j];
        /* the rung's other endpoints' weights */
        const float oc = wc ? PATCH_Q(wc[r] - PG_MSG(pg, id, 1)) : 0.0f;
        const float ob = wb ? PATCH_Q(wb[r] - PG_MSG(pg, id, 0)) : 0.0f;
        if (r == 0) {
            const float la0 = PATCH_Q(logP[0] + (wc ? wc[0] : 0.0f));
            patch_store_ext(pg, id, NEG_INF, pinit_to_pi_at(logP[0], oc),
                            pinit_to_pi_after(evT[1] + bwd[1], la0));
            continue;
        }
        const float lT = evT[r] + fwd[r], lR = evR[r];
        float c = ptemp_to_pi_at(lT, wc ? PATCH_Q(logP[r] + oc) : logP[r]);
        float b = wb ? ptemp_to_pi_before(lR, ob) : lR, n = NEG_INF;
        if (r < Rl - 1)
            n = ptemp_to_pi_after(lT, evT[r + 1] + bwd[r + 1], lR);
        patch_store_ext(pg, id, b, c, n);
    }
}

/* log q and log(1 - q) of atom t (an index into anc_atom_q) */
#define PATCH_LQ(q, t)  log_f((q)[t])
#define PATCH_LQ1(q, t) log1m_f((q)[t])

/*
 * A lost one-round wire's exclusion under the location model, with its patches' step
 * weights. Returns 0 (arrays untouched) when no active patch touches wire a. Otherwise
 * writes lw[t] (each atom's patch weight), lp[k] (log member weight, unnormalized) and
 * *lpe (log empty weight); the unconditional exclusion factor is scale-free, so no
 * normalization is needed. Each atom fires its member with its own probability
 * (anc_atom_q).
 *
 * A member's weight is the SUM over its locations: the locations are exclusive
 * candidates for where the atom was lost, and two of them can enable the same
 * member. A member with one location gets
 * that location's weight exactly (logaddexp_f returns its other argument at -1e30); one
 * with none keeps the weight the caller passed in. A wire with no member (n_mem 0)
 * writes lw and *lpe only.
 */
PATCH_FN int patch_atoms_in(const PatchGraph *pg, int a, int n_mem, float *lw, float *lp,
                            float *lpe)
{
    const int e0 = pg->anc_ep_ptr[a], e1 = pg->anc_ep_ptr[a + 1];
    int any = 0;
    for (int j = e0; j < e1; j++)
        if (PG_ACT(pg, pg->anc_ep_id[j] >> 1)) { any = 1; break; }
    if (!any) return 0;

    const int t0 = pg->anc_atom_ptr[a], nt = pg->anc_atom_ptr[a + 1] - t0;
    for (int t = 0; t < nt; t++) lw[t] = 0.0f;
    for (int j = e0; j < e1; j++) {
        const int id = pg->anc_ep_id[j];
        if (!PG_ACT(pg, id >> 1)) continue;
        const int tg = pg->anc_ep_atom[j];
        for (int t = 0; t < tg; t++) PATCH_ADD(lw[t], PG_MSG(pg, id, 0));
        PATCH_ADD(lw[tg], PG_MSG(pg, id, 1));
    }
    const float *q = pg->anc_atom_q;
    for (int t = 0; t < nt; t++) {
        int m = pg->anc_atom_member[t0 + t];
        if (m >= 0 && m < n_mem) lp[m] = -1e30f;
    }
    float e = -1e30f;
    for (int t = 0; t < nt; t++) {
        float ls = PATCH_Q(log_f(pg->anc_atom_share[t0 + t]) + lw[t]);
        int m = pg->anc_atom_member[t0 + t];
        if (m >= 0 && m < n_mem) {
            lp[m] = logaddexp_f(lp[m], ls + PATCH_LQ(q, t0 + t));
            e = logaddexp_f(e, ls + PATCH_LQ1(q, t0 + t));
        } else {
            e = logaddexp_f(e, ls);
        }
    }
    *lpe = e;
    return 1;
}

/* The exclusion's messages back to wire a's patches (le: the members' extrinsics into
 * the exclusion; unread without a member). */
PATCH_FN void patch_atoms_out(const PatchGraph *pg, int a, int n_mem, const float *lw,
                              const float *le)
{
    const int t0 = pg->anc_atom_ptr[a], nt = pg->anc_atom_ptr[a + 1] - t0;
    const float *q = pg->anc_atom_q;
    float c[MAX_ANC_ATOMS];
    for (int t = 0; t < nt; t++) {
        float ls = PATCH_Q(log_f(pg->anc_atom_share[t0 + t]) + lw[t]);
        int m = pg->anc_atom_member[t0 + t];
        c[t] = (m >= 0 && m < n_mem)
                   ? excl_to_atom(ls, PATCH_LQ(q, t0 + t), PATCH_LQ1(q, t0 + t), le[m])
                   : ls;
    }
    const int e0 = pg->anc_ep_ptr[a], e1 = pg->anc_ep_ptr[a + 1];
    for (int j = e0; j < e1; j++) {
        const int id = pg->anc_ep_id[j];
        if (!PG_ACT(pg, id >> 1)) continue;
        const int tg = pg->anc_ep_atom[j];
        float before = -1e30f, after = -1e30f;
        for (int t = 0; t < tg; t++) before = logaddexp_f(before, c[t]);
        for (int t = tg + 1; t < nt; t++) after = logaddexp_f(after, c[t]);
        PATCH_SUB(before, PG_MSG(pg, id, 0));
        float at = PATCH_Q(c[tg] - PG_MSG(pg, id, 1));
        patch_store_ext(pg, id, before, at, after);
    }
}

#endif /* KERNELS_PATCH_H */
